"""Smoke and unit tests for train.py, evaluate.py, baseline_tfidf.py, and prepare_data.py."""

from __future__ import annotations

import contextlib
import csv
import importlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
_HAS_PANDAS = importlib.util.find_spec("pandas") is not None
_HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class _FakeTensor:
    """Minimal tensor stub used only when PyTorch is not installed."""

    def __init__(self, data, dtype: str = "float32", device: str = "cpu"):
        self.data = np.asarray(data)
        self.dtype = dtype
        self.device = device

    def to(self, *args, **kwargs):
        device = kwargs.get("device", self.device)
        dtype = kwargs.get("dtype", self.dtype)
        for arg in args:
            if isinstance(arg, _FakeDevice) or (isinstance(arg, str) and arg in {"cpu", "cuda", "mps"}):
                device = str(arg)
            elif isinstance(arg, str):
                dtype = arg
        return _FakeTensor(self.data.copy(), dtype=dtype, device=device)

    def float(self):
        return _FakeTensor(self.data.astype(np.float32), dtype="float32", device=self.device)

    def cpu(self):
        return _FakeTensor(self.data.copy(), dtype=self.dtype, device="cpu")

    def tolist(self):
        return self.data.tolist()


class _FakeDevice:
    def __init__(self, kind: str):
        self.type = kind

    def __str__(self) -> str:
        return self.type

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and self.type == other.type


def _build_torch_stub() -> types.ModuleType:
    torch_mod = types.ModuleType("torch")
    torch_mod.device = _FakeDevice
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.tensor = lambda x, dtype=None: _FakeTensor(x, dtype=str(dtype or "int64"))
    torch_mod.argmax = lambda t, dim=-1: _FakeTensor(np.argmax(t.data, axis=dim), dtype="int64", device=t.device)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    torch_mod.no_grad = lambda: _NoGrad()
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    class _CrossEntropyLoss:
        def __init__(self, weight=None):
            self.weight = weight

        def __call__(self, logits, labels):
            if self.weight is not None and (self.weight.dtype != logits.dtype or self.weight.device != logits.device):
                raise RuntimeError(
                    f"dtype/device mismatch: weight=({self.weight.dtype}, {self.weight.device}) "
                    f"vs logits=({logits.dtype}, {logits.device})"
                )
            return _FakeTensor(0.5, dtype=logits.dtype, device=logits.device)

    torch_mod.nn = types.SimpleNamespace(CrossEntropyLoss=_CrossEntropyLoss)
    torch_mod.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
    return torch_mod


def _build_transformers_stub() -> types.ModuleType:
    tf_mod = types.ModuleType("transformers")

    class _Trainer:
        def __init__(self, *args, **kwargs):
            self.args = kwargs.get("args")
            self.model = kwargs.get("model")
            self.compute_metrics = kwargs.get("compute_metrics")

    class _TrainingArguments:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    tf_mod.Trainer = _Trainer
    tf_mod.TrainingArguments = _TrainingArguments
    tf_mod.DataCollatorWithPadding = lambda tokenizer=None: mock.MagicMock()
    tf_mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=mock.MagicMock())
    tf_mod.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=mock.MagicMock())
    tf_mod.set_seed = mock.MagicMock()
    return tf_mod


class _MiniSeries:
    def __init__(self, values: list):
        self._values = list(values)

    @property
    def str(self):
        series = self

        class _StrAccessor:
            def strip(self):
                return _MiniSeries(["" if v is None else str(v).strip() for v in series._values])

        return _StrAccessor()

    def isna(self):
        return _MiniSeries([v is None or (isinstance(v, float) and np.isnan(v)) for v in self._values])

    def any(self):
        return any(bool(v) for v in self._values)

    def map(self, mapping: dict):
        return _MiniSeries([mapping.get(v, np.nan) for v in self._values])

    def astype(self, typ):
        return _MiniSeries([typ(v) for v in self._values])

    def tolist(self):
        return list(self._values)

    def value_counts(self):
        counts: dict = {}
        for v in self._values:
            counts[v] = counts.get(v, 0) + 1
        return _MiniCounts(counts)

    def __ne__(self, other):
        return _MiniSeries([v != other for v in self._values])

    def __or__(self, other):
        return _MiniSeries([a or b for a, b in zip(self._values, other._values)])


class _MiniCounts:
    def __init__(self, counts: dict):
        self._counts = counts

    def sort_index(self):
        return _MiniCounts(dict(sorted(self._counts.items(), key=lambda kv: kv[0])))

    def items(self):
        return self._counts.items()

    def to_dict(self):
        return dict(self._counts)


class _MiniDataFrame:
    def __init__(self, data: dict[str, list] | list[dict]):
        if isinstance(data, list):
            keys = list(data[0].keys()) if data else []
            self._cols = {k: [row.get(k) for row in data] for k in keys}
        else:
            self._cols = {k: list(v) for k, v in data.items()}
        self._index = None
        self._columns = None

    @property
    def columns(self):
        return list(self._cols.keys())

    def __len__(self):
        if not self._cols:
            return 0
        first = next(iter(self._cols.values()))
        return len(first)

    def __getitem__(self, key):
        if isinstance(key, str):
            return _MiniSeries(self._cols[key])
        if isinstance(key, list):
            return _MiniDataFrame({k: self._cols[k] for k in key})
        if isinstance(key, _MiniSeries):
            mask = key.tolist()
            return _MiniDataFrame({k: [v for v, m in zip(vals, mask) if m] for k, vals in self._cols.items()})
        raise KeyError(key)

    def __setitem__(self, key, val):
        self._cols[key] = val.tolist() if isinstance(val, _MiniSeries) else list(val)

    def drop(self, columns=None, errors="raise"):
        cols = dict(self._cols)
        for c in columns or []:
            cols.pop(c, None)
        return _MiniDataFrame(cols)

    def merge(self, other, on: str, how: str = "inner", validate: str | None = None):
        other_map = {}
        for i in range(len(other)):
            key = other._cols[on][i]
            other_map[key] = {k: other._cols[k][i] for k in other.columns if k != on}
        rows = []
        for i in range(len(self)):
            key = self._cols[on][i]
            if key in other_map:
                row = {k: self._cols[k][i] for k in self.columns}
                row.update(other_map[key])
                rows.append(row)
        return _MiniDataFrame(rows)

    def dropna(self, subset=None):
        cols = list(subset or self.columns)
        keep = []
        for i in range(len(self)):
            if all(self._cols[c][i] not in (None, "") for c in cols):
                keep.append(i)
        return _MiniDataFrame({k: [v[i] for i in keep] for k, v in self._cols.items()})

    def rename(self, columns: dict[str, str]):
        return _MiniDataFrame({columns.get(k, k): v for k, v in self._cols.items()})

    def to_csv(self, path, index: bool = True):
        out = Path(path)
        if self._index is not None and index:
            headers = [""] + list(self._columns or self.columns)
            with out.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                for r_idx, row_label in enumerate(self._index):
                    writer.writerow([row_label] + [self._cols[c][r_idx] for c in (self._columns or self.columns)])
            return
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.columns)
            for i in range(len(self)):
                writer.writerow([self._cols[c][i] for c in self.columns])


def _build_pandas_stub() -> types.ModuleType:
    pd_mod = types.ModuleType("pandas")

    def _DataFrame(data, index=None, columns=None):
        if isinstance(data, np.ndarray):
            cols = {str(col): data[:, j].tolist() for j, col in enumerate(columns)}
            df = _MiniDataFrame(cols)
            df._index = list(index) if index is not None else None
            df._columns = list(columns) if columns is not None else None
            return df
        return _MiniDataFrame(data)

    def _read_csv(path, dtype=None, keep_default_na=True):
        with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return _MiniDataFrame({c: [] for c in (reader.fieldnames or [])})
            return _MiniDataFrame(rows)

    pd_mod.DataFrame = _DataFrame
    pd_mod.read_csv = _read_csv
    return pd_mod


def _build_sklearn_stubs() -> dict[str, types.ModuleType]:
    sklearn_mod = types.ModuleType("sklearn")
    metrics_mod = types.ModuleType("sklearn.metrics")
    model_sel_mod = types.ModuleType("sklearn.model_selection")
    utils_mod = types.ModuleType("sklearn.utils")
    cw_mod = types.ModuleType("sklearn.utils.class_weight")
    fe_mod = types.ModuleType("sklearn.feature_extraction")
    fe_text_mod = types.ModuleType("sklearn.feature_extraction.text")
    lm_mod = types.ModuleType("sklearn.linear_model")

    def _accuracy(y_true, y_pred):
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    def _f1(y_true, y_pred, average="macro", zero_division=0):
        labels = sorted(set(y_true) | set(y_pred))
        scores = []
        weights = []
        for c in labels:
            tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
            fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
            fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
            denom = 2 * tp + fp + fn
            scores.append((2 * tp / denom) if denom else float(zero_division))
            weights.append(sum(1 for yt in y_true if yt == c))
        if average == "weighted":
            total = sum(weights) or 1
            return float(sum(s * w for s, w in zip(scores, weights)) / total)
        return float(np.mean(scores)) if scores else 0.0

    def _classification_report(y_true, y_pred, labels=None, target_names=None, output_dict=False, zero_division=0):
        present = sorted(set(y_true) | set(y_pred))
        if labels is None:
            if target_names is not None and len(present) != len(target_names):
                raise ValueError(
                    f"Number of classes, {len(present)}, does not match size of target_names, {len(target_names)}."
                )
            labels = present
        names = target_names if target_names is not None else [str(i) for i in labels]
        out = {}
        for lbl, name in zip(labels, names):
            support = sum(1 for yt in y_true if yt == lbl)
            out[name] = {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": support}
        return out

    def _confusion_matrix(y_true, y_pred, labels=None):
        lbls = labels if labels is not None else sorted(set(y_true) | set(y_pred))
        idx = {l: i for i, l in enumerate(lbls)}
        mat = np.zeros((len(lbls), len(lbls)), dtype=int)
        for yt, yp in zip(y_true, y_pred):
            if yt in idx and yp in idx:
                mat[idx[yt], idx[yp]] += 1
        return mat

    def _train_test_split(data, test_size=0.3, random_state=42, stratify=None):
        n = len(data)
        split = max(1, int(round(n * (1.0 - test_size))))
        left = _MiniDataFrame({k: v[:split] for k, v in data._cols.items()})
        right = _MiniDataFrame({k: v[split:] for k, v in data._cols.items()})
        return left, right

    class _FakeTfidf:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, texts):
            return np.ones((len(texts), 2), dtype=float)

        def transform(self, texts):
            return np.ones((len(texts), 2), dtype=float)

    class _FakeLogReg:
        def __init__(self, **kwargs):
            self.default_pred = 0

        def fit(self, x, y):
            self.default_pred = int(y[0])
            return self

        def predict(self, x):
            return np.full(len(x), self.default_pred, dtype=int)

    metrics_mod.accuracy_score = _accuracy
    metrics_mod.f1_score = _f1
    metrics_mod.classification_report = _classification_report
    metrics_mod.confusion_matrix = _confusion_matrix
    model_sel_mod.train_test_split = _train_test_split
    cw_mod.compute_class_weight = lambda class_weight, classes, y: np.ones(len(classes), dtype=np.float32)
    fe_text_mod.TfidfVectorizer = _FakeTfidf
    lm_mod.LogisticRegression = _FakeLogReg

    return {
        "sklearn": sklearn_mod,
        "sklearn.metrics": metrics_mod,
        "sklearn.model_selection": model_sel_mod,
        "sklearn.utils": utils_mod,
        "sklearn.utils.class_weight": cw_mod,
        "sklearn.feature_extraction": fe_mod,
        "sklearn.feature_extraction.text": fe_text_mod,
        "sklearn.linear_model": lm_mod,
    }


@contextlib.contextmanager
def _import_script(module_name: str):
    """Import a top-level script, stubbing heavy optional deps only when missing."""
    injected: dict[str, types.ModuleType] = {}
    if not _HAS_TORCH:
        injected["torch"] = _build_torch_stub()
    if not _HAS_TRANSFORMERS:
        injected["transformers"] = _build_transformers_stub()
    if not _HAS_PANDAS:
        injected["pandas"] = _build_pandas_stub()
    if not _HAS_SKLEARN:
        injected.update(_build_sklearn_stubs())

    prev = {k: sys.modules.get(k) for k in list(injected) + [module_name]}
    try:
        for k, mod in injected.items():
            sys.modules[k] = mod
        sys.modules.pop(module_name, None)
        mod = importlib.import_module(module_name)
        yield mod
    finally:
        sys.modules.pop(module_name, None)
        for k, old in prev.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old


class TestScripts(unittest.TestCase):
    def test_train_seeding_order_and_training_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, _import_script("train") as train_mod:
            tmp = Path(tmp_dir)
            train_csv = tmp / "train.csv"
            val_csv = tmp / "val.csv"
            out_dir = tmp / "out"
            train_csv.write_text("document_id,text,frame_label\nd1,alpha beta,0\nd2,gamma delta,1\n", encoding="utf-8")
            val_csv.write_text("document_id,text,frame_label\nd3,alpha,0\nd4,delta,1\n", encoding="utf-8")

            events: list[str] = []
            captured_args: dict = {}
            captured_trainer_kwargs: dict = {}

            fake_tok = mock.MagicMock()
            fake_tok.return_value = {"input_ids": [[1, 2], [1, 3]], "attention_mask": [[1, 1], [1, 1]]}

            def fake_set_seed(seed: int) -> None:
                events.append(f"set_seed:{seed}")

            def fake_load_split(path, task, require_document_id=False):
                events.append(f"load:{Path(path).name}")
                return ["alpha", "beta"], [0, 1], None

            def fake_from_pretrained(*args, **kwargs):
                events.append("from_pretrained")
                return mock.MagicMock()

            class FakeTrainingArgs:
                def __init__(self, **kwargs):
                    captured_args.update(kwargs)

            def fake_trainer_init(self, *args, **kwargs):
                captured_trainer_kwargs.update(kwargs)
                self.class_weights = kwargs.get("class_weights")

            with (
                mock.patch.object(train_mod, "set_seed", side_effect=fake_set_seed),
                mock.patch.object(train_mod, "load_split_data", side_effect=fake_load_split),
                mock.patch.object(train_mod.AutoTokenizer, "from_pretrained", return_value=fake_tok),
                mock.patch.object(train_mod.AutoModelForSequenceClassification, "from_pretrained", side_effect=fake_from_pretrained),
                mock.patch.object(train_mod, "TrainingArguments", FakeTrainingArgs),
                mock.patch.object(train_mod.WeightedTrainer, "__init__", fake_trainer_init),
                mock.patch.object(train_mod.WeightedTrainer, "train", return_value=None, create=True),
                mock.patch.object(train_mod.WeightedTrainer, "save_model", return_value=None, create=True),
                mock.patch.object(sys, "argv", [
                    "train.py",
                    "--task", "frame",
                    "--train_file", str(train_csv),
                    "--val_file", str(val_csv),
                    "--output_dir", str(out_dir),
                    "--seed", "123",
                ]),
            ):
                train_mod.main()

            self.assertEqual(events[0], "set_seed:123")
            self.assertLess(events.index("set_seed:123"), events.index("from_pretrained"))
            self.assertEqual(captured_args["metric_for_best_model"], "macro_f1")
            self.assertTrue(captured_args["greater_is_better"])
            self.assertEqual(captured_args["save_total_limit"], 1)
            self.assertEqual(captured_args["eval_strategy"], "epoch")
            self.assertEqual(captured_args["save_strategy"], "epoch")
            self.assertTrue(captured_args["load_best_model_at_end"])
            self.assertIs(captured_trainer_kwargs["compute_metrics"], train_mod.compute_metrics)

    def test_weighted_trainer_compute_loss_mixed_precision_and_no_mutation(self) -> None:
        with _import_script("train") as train_mod:
            torch_mod = train_mod.torch
            class_weights = torch_mod.tensor([1.0, 2.0, 3.0], dtype=torch_mod.float32)

            with mock.patch.object(train_mod.Trainer, "__init__", return_value=None):
                trainer = train_mod.WeightedTrainer(class_weights=class_weights)

            logits = (
                torch_mod.tensor([[2.0, 0.5, 0.1], [0.1, 2.0, 0.2]], dtype=torch_mod.float16)
                if _HAS_TORCH
                else _FakeTensor([[2.0, 0.5, 0.1], [0.1, 2.0, 0.2]], dtype="float16", device="cpu")
            )
            labels = torch_mod.tensor([0, 1])
            inputs = {"input_ids": torch_mod.tensor([[1, 2], [3, 4]]), "labels": labels}
            fake_model = mock.MagicMock(return_value=types.SimpleNamespace(logits=logits))

            loss = trainer.compute_loss(fake_model, inputs)
            self.assertIn("labels", inputs)
            self.assertNotIn("labels", fake_model.call_args.kwargs)
            self.assertIsNotNone(loss)

            metrics = train_mod.compute_metrics((np.array([[3.0, 0.1], [0.2, 4.0]]), np.array([0, 1])))
            self.assertEqual(metrics["accuracy"], 1.0)
            self.assertEqual(metrics["macro_f1"], 1.0)

    def test_evaluate_mps_device_selection_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, _import_script("evaluate") as eval_mod:
            tmp = Path(tmp_dir)

            with (
                mock.patch.object(eval_mod.torch.cuda, "is_available", return_value=False),
                mock.patch.object(eval_mod.torch.backends.mps, "is_available", return_value=True),
            ):
                self.assertEqual(str(eval_mod.select_device()), "mps")

            # Missing document_id must fail before loading tokenizer/model.
            bad_csv = tmp / "missing_doc.csv"
            bad_csv.write_text("text,frame_label\nhello,0\n", encoding="utf-8")
            tok_loader = mock.MagicMock()
            with (
                mock.patch.object(eval_mod.AutoTokenizer, "from_pretrained", tok_loader),
                mock.patch.object(sys, "argv", [
                    "evaluate.py",
                    "--task", "frame",
                    "--test_file", str(bad_csv),
                    "--model_dir", str(tmp / "model"),
                    "--out_dir", str(tmp / "eval_out"),
                ]),
            ):
                with self.assertRaises(ValueError):
                    eval_mod.main()
            tok_loader.assert_not_called()

            # Split missing rare class F3 (label 2) must succeed.
            test_csv = tmp / "test_no_f3.csv"
            test_csv.write_text(
                "document_id,text,frame_label\nd1,hello world,0\nd2,debt story,1\nd3,policy,4\n",
                encoding="utf-8",
            )
            fake_tok = mock.MagicMock()
            fake_tok.return_value = {
                "input_ids": eval_mod.torch.tensor([[1, 2], [1, 3], [1, 4]]),
                "attention_mask": eval_mod.torch.tensor([[1, 1], [1, 1], [1, 1]]),
            }
            fake_logits = eval_mod.torch.tensor(
                [[5.0, 0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 5.0]],
                dtype=eval_mod.torch.float32,
            )
            fake_model = mock.MagicMock()
            fake_model.return_value = types.SimpleNamespace(logits=fake_logits)

            out_dir = tmp / "eval_ok"
            with (
                mock.patch.object(eval_mod.AutoTokenizer, "from_pretrained", return_value=fake_tok),
                mock.patch.object(eval_mod.AutoModelForSequenceClassification, "from_pretrained", return_value=fake_model),
                mock.patch.object(eval_mod, "select_device", return_value=eval_mod.torch.device("cpu")),
                mock.patch.object(sys, "argv", [
                    "evaluate.py",
                    "--task", "frame",
                    "--test_file", str(test_csv),
                    "--model_dir", str(tmp / "model"),
                    "--out_dir", str(out_dir),
                ]),
            ):
                eval_mod.main()

            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["n_test"], 3)
            self.assertIn("F3", metrics["per_class"])
            self.assertTrue((out_dir / "confusion_matrix.csv").is_file())
            self.assertTrue((out_dir / "predictions.csv").is_file())

    def test_baseline_tfidf_missing_rare_class_and_empty_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, _import_script("baseline_tfidf") as tfidf_mod:
            tmp = Path(tmp_dir)
            splits = tmp / "splits"
            splits.mkdir()
            # Intentionally omit F3 (2) from test.csv.
            (splits / "train.csv").write_text(
                "document_id,text,frame_label\n"
                "d1,solar grid financing investment,0\n"
                "d2,sovereign debt loan agreement,1\n"
                "d3,community protest land dispute,2\n"
                "d4,environmental permit forest law,3\n"
                "d5,geopolitics strategic belt road,4\n"
                "d6,economic growth solar tariff,0\n"
                "d7,external debt repayment risk,1\n"
                "d8,local identity social friction,2\n"
                "d9,governance audit river pollution,3\n"
                "d10,diplomatic summit security pact,4\n",
                encoding="utf-8",
            )
            (splits / "test.csv").write_text(
                "document_id,text,frame_label\n"
                "t1,solar financing growth,0\n"
                "t2,sovereign loan debt,1\n"
                "t3,governance law audit,3\n",
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            metrics = tfidf_mod.run("frame", splits, out_dir)
            self.assertIn("F3", metrics["per_class"])
            self.assertTrue((out_dir / "tfidf_frame_confusion_matrix.csv").is_file())

            # Empty text must fail rather than coercing to "nan".
            (splits / "test.csv").write_text("document_id,text,frame_label\nt1,,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tfidf_mod.run("frame", splits, out_dir)

    def test_prepare_data_drops_reasoning_and_writes_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, _import_script("prepare_data") as prep_mod:
            tmp = Path(tmp_dir)
            labels_csv = tmp / "coded_outputs.csv"
            texts_csv = tmp / "texts.csv"
            out_dir = tmp / "splits"

            frames = ["F1", "F2", "F3", "F4", "F5"]
            stances = ["Supportive", "Neutral", "Opposed"]
            label_rows = ["document_id,stance_code,frame_code,reasoning"]
            text_rows = ["document_id,full_text"]
            for idx in range(25):
                doc_id = f"doc_{idx:02d}"
                label_rows.append(f"{doc_id},{stances[idx % 3]},{frames[idx % 5]},LEAK_MARKER_{idx}")
                text_rows.append(f"{doc_id},Article body text number {idx}.")
            # Add one blank text row that should be filtered out.
            label_rows.append("doc_blank,Neutral,F1,LEAK_MARKER_BLANK")
            text_rows.append("doc_blank,   ")

            labels_csv.write_text("\n".join(label_rows) + "\n", encoding="utf-8")
            texts_csv.write_text("\n".join(text_rows) + "\n", encoding="utf-8")

            with mock.patch.object(sys, "argv", [
                "prepare_data.py",
                "--labels", str(labels_csv),
                "--texts", str(texts_csv),
                "--out_dir", str(out_dir),
                "--seed", "42",
            ]):
                prep_mod.main()

            for split_name in ("train.csv", "val.csv", "test.csv"):
                content = (out_dir / split_name).read_text(encoding="utf-8")
                self.assertNotIn("LEAK_MARKER", content)
                header = content.splitlines()[0].split(",")
                self.assertNotIn("reasoning", header)
                self.assertEqual(header, ["document_id", "text", "frame_label", "stance_label"])

            stats = json.loads((out_dir / "split_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["total"], 25)


if __name__ == "__main__":
    unittest.main()
