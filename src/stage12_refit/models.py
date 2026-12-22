"""Adapt only the terminal return of the pinned functions. No second fit."""
import ast
import inspect
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from .core import check, save, sha


def fit_object(function, result, fitted, *args, **kwargs):
    lines, first_line = inspect.getsourcelines(function)
    tree = ast.increment_lineno(ast.parse("".join(lines)), first_line - 1)
    terminal = tree.body[0].body[-1]
    check(isinstance(terminal, ast.Return) and isinstance(terminal.value, ast.Name)
          and terminal.value.id == result, "FROZEN_RETURN_CHANGED")
    terminal.value = ast.Tuple(elts=[terminal.value, ast.Name(id=fitted, ctx=ast.Load())],
                               ctx=ast.Load())
    namespace = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(function), "exec"), namespace)
    return namespace[function.__name__](*args, **kwargs)


def new_gru(function, settings, static_width, channels):
    # The original class is local and therefore cannot be pickled by name.
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    from typing import Any

    lines, first_line = inspect.getsourcelines(function)
    tree = ast.increment_lineno(ast.parse("".join(lines)), first_line - 1)
    classes = [node for node in tree.body[0].body
               if isinstance(node, ast.ClassDef) and node.name == "Model"]
    check(len(classes) == 1, "FROZEN_MODEL_CLASS_CHANGED")
    namespace = dict(torch=torch, nn=nn, pack_padded_sequence=pack_padded_sequence,
                     pad_packed_sequence=pad_packed_sequence, Any=Any, settings=settings,
                     train_static=np.empty((0, static_width)), train_values=np.empty((0, 0, channels)))
    exec(compile(ast.Module(body=classes, type_ignores=[]), inspect.getfile(function), "exec"), namespace)
    return namespace["Model"]()


def event_score(model, static, events):
    import torch
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(static, dtype=torch.float32, device=device),
                       torch.as_tensor(events.values, dtype=torch.float32, device=device),
                       torch.as_tensor(events.lengths, dtype=torch.int64, device=device))
        scores = torch.sigmoid(logits).cpu().numpy().astype(float)
    active = np.arange(scores.shape[1])[None, :] < events.lengths[:, None]
    return np.where(active, scores, np.nan)


def identical(first, second):
    first, second = np.asarray(first), np.asarray(second)
    check(first.dtype == second.dtype and np.array_equal(first, second, equal_nan=True),
          "RELOAD_ARRAY_MISMATCH")


def logistic_spec(pipeline, x_train, strict):
    transform = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    check(list(estimator.classes_) == [0, 1] and estimator.coef_.shape[0] == 1,
          "FAILURE_CLASS_CHANGED")
    z = transform.transform(x_train)
    numeric = list(strict.NUMERIC_MODEL_FEATURES)
    levels = transform.named_transformers_["eus_n"].categories_[0]
    check(z.shape[1] == len(numeric) + len(levels), "DESIGN_ORDER_CHANGED")
    ref = np.median(z, axis=0)
    ref[len(numeric):] = 0
    ref[len(numeric) + z[:, len(numeric):].sum(axis=0).argmax()] = 1
    scaler = transform.named_transformers_["numeric"].named_steps["scaler"]
    raw_reference = ref[:len(numeric)] * scaler.scale_ + scaler.mean_
    return dict(raw_order=list(x_train.columns), design_order=transform.get_feature_names_out().tolist(),
                numeric_reference_original=raw_reference.tolist(), numeric_scale=scaler.scale_.tolist(),
                numeric=numeric, categorical=strict.EUS_N_COLUMN, levels=levels.tolist(),
                reference=ref.tolist(), reference_rule="development transformed numeric median and modal category",
                classes=estimator.classes_.tolist(), beta=estimator.coef_[0].tolist(),
                intercept=float(estimator.intercept_[0]), estimator_parameters=estimator.get_params())


def fit_logistic(ctx, out, manifest, checkpoint=lambda stage: None):
    m, settings, data = ctx.modules, ctx.s1, ctx.data
    train, val = data["development"], data["validation"]
    original, fitted = fit_object(m.stage1._fit_comparator, "probability", "pipeline",
                                  train.x, pd.Series(train.y), val.x, settings=settings)
    spec = logistic_spec(fitted, train.x, m.strict)
    path = out / "logistic.joblib"
    joblib.dump(fitted, path)
    save(out / "design.json", spec)
    manifest["artifacts"] = {p.name: sha(p) for p in (path, out / "design.json")}
    checkpoint("ARTIFACTS_SAVED")
    restored = joblib.load(path)
    scores = {}
    for name, part in data.items():
        identical(fitted.named_steps["preprocessor"].transform(part.x),
                  restored.named_steps["preprocessor"].transform(part.x))
        if name != "development":
            prob = restored.predict_proba(part.x)[:, 1]
            identical(fitted.predict_proba(part.x)[:, 1], prob)
            if name == "validation":
                identical(original, prob)
            scores[name] = prob
    return SimpleNamespace(model=restored, spec=spec, scores=scores)


def transform(m, part, states):
    static_state, scaler = states
    intra = m.features.parse_intraoperative(part.frame)
    raw = m.features.build_dynamic_raw(part.frame)
    static = m.dev.transform_static(part.x, intra, part.groups, static_state)
    events = m.features.transform_dynamic_events(raw, scaler, part.groups)
    check(static.shape[1] == 33 and events.values.shape[2] == 13 and (events.lengths > 0).all(),
          "FROZEN_DIMENSION_OR_EVENT_SUPPORT_CHANGED")
    return SimpleNamespace(static=static, events=events, raw=raw, intra=intra)


def fit_gru(ctx, out, manifest, checkpoint=lambda stage: None):
    import torch

    m, s, data = ctx.modules, ctx.s2, ctx.data
    check(manifest["device"]["deterministic_algorithms"], "DEVICE_PREFLIGHT_REQUIRED")
    train = data["development"]
    positions = np.arange(len(train.y))
    states = (m.dev.fit_static_state(train.x, m.features.parse_intraoperative(train.frame),
                                     train.groups, positions, strict=m.strict),
              m.features.fit_dynamic_scaler(m.features.build_dynamic_raw(train.frame), positions, train.groups))
    prepared = {name: transform(m, part, states) for name, part in data.items()}
    fit, val = prepared["development"], prepared["validation"]
    original, model = fit_object(m.stage2._fit_fixed_epochs, "event_probability", "model",
                                 fit.static, fit.events, train.y, val.static, val.events, settings=s)
    weights, preprocess = out / "gru.pt", out / "preprocess.joblib"
    torch.save(model.state_dict(), weights)
    joblib.dump(states, preprocess)
    static, scaler = states
    design = list(static["numeric_columns"]) + [f"{static['eus_column']}={i}" for i in (-1, 0, 1, 2, 3)]
    for group in static["categorical_groups"]:
        design.extend(group)
    design.extend(static["surgery_group_levels"])
    save(out / "design.json", dict(static_order=design, dynamic_order=list(scaler.feature_names),
                                   event_slots=list(scaler.time_steps), target="failure=1", output="sigmoid"))
    manifest["artifacts"] = {p.name: sha(p) for p in (weights, preprocess, out / "design.json")}
    checkpoint("ARTIFACTS_SAVED")
    restored_states = joblib.load(preprocess)
    device = next(model.parameters()).device
    restored = new_gru(m.stage2._fit_fixed_epochs, s, 33, 13).to(device)
    restored.load_state_dict(torch.load(weights, weights_only=True, map_location=device), strict=True)
    scores = {}
    for name, part in data.items():
        before, after = prepared[name], transform(m, part, restored_states)
        identical(before.static, after.static)
        for attr in ("values", "lengths", "pod_indices"):
            identical(getattr(before.events, attr), getattr(after.events, attr))
        prepared[name] = after
        if name != "development":
            prob = event_score(restored, after.static, after.events)
            identical(event_score(model, before.static, before.events), prob)
            if name == "validation":
                identical(original, prob)
            scores[name] = m.dev._carry_event_predictions_to_pods(
                prob, after.events.pod_indices, after.events.lengths, part.groups)
    return SimpleNamespace(model=restored, states=restored_states, prepared=prepared, scores=scores)
