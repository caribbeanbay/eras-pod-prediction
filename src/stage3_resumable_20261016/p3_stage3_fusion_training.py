"""GRU·텍스트 단독·late/gated fusion의 연구자 실행용 실험 엔진.

기존 GRU event 학습과 v2 텍스트 POD 학습 함수를 그대로 호출한다.
세 분할은 모두 기존 Train 내부이다. 평가 분할은 epoch 선택이나 fusion 적합에
쓰지 않는다. 명시된 checkpoint_dir가 있을 때만 재개 상태를 저장한다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import nullcontext
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from p3_stage3_gru_klue_training import (
    TrainingContractError, TrainingSettings, _check_settings, _indices,
    _validate_arrays, fit_fold,
)
from p3_stage3_transformer_development import GROUP_CUTOFFS, fit_transformer_fold


COMPARISONS = ("structured_gru", "nursing_transformer", "late_logistic", "gated_fusion")


@dataclass(frozen=True)
class FusionSettings:
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 32
    dropout: float = 0.3
    seed: int = 42
    gradient_clip_norm: float = 1.0
    late_max_iter: int = 100


@dataclass(repr=False)
class ExperimentFoldResult:
    """개별 예측은 상위 OOF 조립용 메모리에만 존재한다."""
    probabilities: dict[str, np.ndarray] = field(repr=False)
    summaries: dict[str, dict] = field(repr=False)

    def __repr__(self):
        return "ExperimentFoldResult(individual_outputs=HIDDEN)"


def validate_fusion_settings(settings: FusionSettings) -> None:
    for name in ("epochs", "batch_size", "hidden_dim", "late_max_iter"):
        if type(getattr(settings, name)) is not int or getattr(settings, name) < 1:
            raise TrainingContractError("FUSION_SETTINGS_INVALID")
    if type(settings.seed) is not int or settings.seed < 0:
        raise TrainingContractError("FUSION_SETTINGS_INVALID")
    for name in ("learning_rate", "gradient_clip_norm"):
        value = getattr(settings, name)
        if not math.isfinite(value) or value <= 0:
            raise TrainingContractError("FUSION_SETTINGS_INVALID")
    if (not math.isfinite(settings.weight_decay) or settings.weight_decay < 0
            or not math.isfinite(settings.dropout) or not 0 <= settings.dropout < 1):
        raise TrainingContractError("FUSION_SETTINGS_INVALID")


def _validate_partitions(prepared, y, groups, patients, train_index, calibration_index,
                         evaluation_index):
    values = _validate_arrays(
        prepared.x_static, prepared.event_values, prepared.event_pod_indices,
        prepared.event_lengths, y, groups, patients, train_index, calibration_index,
        GROUP_CUTOFFS)
    static, dynamic, pods, lengths, labels, group_array, train, calibration = values
    evaluation = _indices(evaluation_index, len(labels))
    ids = np.asarray(patients, dtype=object)
    for left, right in ((train, evaluation), (calibration, evaluation)):
        if np.intersect1d(left, right).size:
            raise TrainingContractError("EXPERIMENT_PARTITION_INDEX_OVERLAP")
        if set(ids[left]).intersection(ids[right]):
            raise TrainingContractError("EXPERIMENT_PARTITION_PATIENT_OVERLAP")
    for row in evaluation:
        if not isinstance(ids[row], str) or not ids[row].strip():
            raise TrainingContractError("PATIENT_IDENTITY_INVALID")
        group = str(group_array[row])
        length = int(lengths[row])
        if group not in GROUP_CUTOFFS:
            raise TrainingContractError("SURGERY_GROUP_INVALID")
        if not 1 <= length <= 7:
            raise TrainingContractError("NO_UPDATE_EVENT_OR_INVALID_LENGTH")
        active = pods[row, :length]
        if (np.any(active < 0) or np.any(active > GROUP_CUTOFFS[group])
                or np.any(np.diff(active) <= 0) or np.any(pods[row, length:] != -1)):
            raise TrainingContractError("EVENT_POD_AXIS_INVALID")
    return static, dynamic, pods, lengths, labels, group_array, train, calibration, evaluation


def _empty_text_batch(text):
    """원문/토큰을 저장하지 않고, POD별 텍스트를 모두 가린 진단 입력."""
    import torch
    required = {"input_ids", "attention_mask", "episode_index", "pod_index",
                "chunk_index", "availability"}
    if not isinstance(text, dict) or set(text) != required:
        raise TrainingContractError("DAILY_TOKEN_PROVIDER_INVALID")
    return {key: torch.zeros_like(value) if key == "availability" else value[:0]
            for key, value in text.items()}


def _extract(model, *, kind, arrays, indices, batch_size, device, token_provider,
             mask_text=False, precision="float32"):
    import torch
    static, dynamic, pods, lengths = arrays
    pieces = {key: [] for key in ("logits", "features", "availability")}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            common = (torch.from_numpy(static[selected]).to(device),
                      torch.from_numpy(dynamic[selected]).to(device),
                      torch.from_numpy(lengths[selected]).to(device),
                      torch.from_numpy(pods[selected]).to(device))
            if kind == "structured":
                output = model.extract_features(*common)
            else:
                tokens = token_provider(selected.copy())
                if mask_text:
                    tokens = _empty_text_batch(tokens)
                with (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                      if precision == "bfloat16" else nullcontext()):
                    output = model.encode_features(*common, text_batch=tokens)
            if not isinstance(output, dict) or not set(pieces).issubset(output):
                raise TrainingContractError("EXPERIMENT_FEATURE_API_INVALID")
            logits, features, availability = (output[key] for key in pieces)
            if (not all(isinstance(value, torch.Tensor) for value in (logits, features, availability))
                    or logits.shape != (len(selected), 7)
                    or features.ndim != 3 or features.shape[:2] != logits.shape
                    or features.shape[2] < 1 or availability.shape != logits.shape
                    or availability.dtype != torch.bool or not bool(torch.isfinite(features).all())):
                raise TrainingContractError("EXPERIMENT_FEATURE_OUTPUT_INVALID")
            if kind == "structured":
                if not bool(torch.isfinite(logits[availability]).all()):
                    raise TrainingContractError("EXPERIMENT_FEATURE_OUTPUT_INVALID")
            elif not bool(torch.isfinite(logits).all()):
                raise TrainingContractError("EXPERIMENT_FEATURE_OUTPUT_INVALID")
            for key in pieces:
                value = output[key].detach().cpu()
                pieces[key].append(value.numpy().copy() if key == "availability"
                                   else value.float().numpy().copy())
    return {key: np.concatenate(value, axis=0) for key, value in pieces.items()}


def _base_summary(fitted, curve):
    return {"best_epoch": int(fitted.best_epoch),
            "epochs_completed": int(fitted.epochs_completed),
            "selection_calibration_metrics": dict(fitted.metrics),
            "selection_calibration_curve": getattr(fitted, "training_curve", None) or curve,
            "selection_scope": "calibration_partition_within_train_only"}


def run_experiment_fold(*, prepared: Any, y: Any, groups: Any, patients: Any,
                        train_index: Any, calibration_index: Any, evaluation_index: Any,
                        token_provider: Callable, structured_factory: Callable,
                        text_factory: Callable, structured_settings: TrainingSettings,
                        text_settings: TrainingSettings, fusion_settings: FusionSettings,
                        fold: int, stage2: Any, runtime: dict | None = None,
                        progress_callback: Callable | None = None,
                        checkpoint_dir=None, resume=False,
                        checkpoint_context=None) -> ExperimentFoldResult:
    """3-fold 학습/1-fold 선택·fusion 적합/1-fold 평가를 조립한다.

    전처리는 호출자가 train_index에서만 fit해야 한다. 반환 예측은 evaluation_index
    순서이며 네 비교군 모두 같은 GRU 관측 가능 POD와 수술군 창을 사용한다.
    결측 간호일지를 이유로 수술건을 제거하지 않는다. 각 base의 최적 가중치는
    일시적으로 메모리에서 재사용하며 반환값/집계에 포함하지 않는다.
    """
    import torch
    from p3_stage3_fusion_models import LogisticFusion, GatedFusion
    from p3_stage3_training_checkpoint import (
        atomic_torch_save, load_checkpoint_payload, capture_rng_state, restore_rng_state,
        training_binding,
    )

    _check_settings(structured_settings)
    _check_settings(text_settings)
    validate_fusion_settings(fusion_settings)
    if type(fold) is not int or fold not in range(5) or not callable(token_provider):
        raise TrainingContractError("EXPERIMENT_RUNTIME_INVALID")
    if structured_settings.require_cuda != text_settings.require_cuda:
        raise TrainingContractError("EXPERIMENT_DEVICE_POLICY_MISMATCH")
    runtime = dict(runtime or {"accumulation_steps": 1, "precision": "float32"})
    if (set(runtime) != {"accumulation_steps", "precision"}
            or type(runtime["accumulation_steps"]) is not int or runtime["accumulation_steps"] < 1
            or runtime["precision"] not in ("float32", "bfloat16")):
        raise TrainingContractError("EXPERIMENT_RUNTIME_INVALID")
    (static, dynamic, pods, lengths, labels, group_array, train, calibration,
     evaluation) = _validate_partitions(prepared, y, groups, patients, train_index,
                                        calibration_index, evaluation_index)
    arrays = (static, dynamic, pods, lengths)
    selected = np.concatenate([calibration, evaluation])
    cal_count = len(calibration)
    device = torch.device("cuda" if text_settings.require_cuda else "cpu")
    summaries, extracted = {}, {}

    def checkpoint_arguments(name):
        if checkpoint_dir is None:
            return {}
        path = Path(checkpoint_dir) / (name + ".pt")
        return {"checkpoint_path": path,
                "resume": resume and path.exists(),
                "checkpoint_context": {"run": checkpoint_context, "phase": name, "fold": fold}}

    def phase(stage, comparison, **info):
        if progress_callback:
            progress_callback({"stage": stage, "comparison": comparison, "fold": fold, **info})

    def progress_for(name, curve):
        def callback(info):
            # 기존 callback은 수치와 고정 키로 된 집계만 전달한다.
            curve.append(dict(info))
            if progress_callback:
                progress_callback({"comparison": name, **info})
        return callback

    curve = []
    phase("BASE_TRAINING_STARTED", "structured_gru", max_epochs=structured_settings.max_epochs,
          early_stopping_patience=structured_settings.early_stopping_patience)
    fitted = fit_fold(
        x_static=static, event_values=dynamic, event_pod_indices=pods, event_lengths=lengths,
        labels_failure=labels, groups=group_array, patient_ids=patients,
        train_index=train, validation_index=calibration, token_provider=None,
        model_factory=structured_factory, settings=structured_settings, fold=fold,
        stage2=stage2, progress_callback=progress_for("structured_gru", curve),
        **checkpoint_arguments("structured_gru"))
    phase("BASE_TRAINING_COMPLETE", "structured_gru", best_epoch=int(fitted.best_epoch),
          epochs_completed=int(fitted.epochs_completed))
    summaries["structured_gru"] = _base_summary(fitted, curve)
    summaries["structured_gru"]["role"] = "matched_gru_baseline"
    phase("BEST_MODEL_LOADING_STARTED", "structured_gru")
    model = structured_factory().to(device)
    model.load_state_dict(fitted.best_state)
    del fitted
    phase("FEATURE_EXTRACTION_STARTED", "structured_gru")
    extracted["structured"] = _extract(model, kind="structured", arrays=arrays,
        indices=selected, batch_size=structured_settings.batch_size, device=device,
        token_provider=token_provider)
    phase("FEATURE_EXTRACTION_COMPLETE", "structured_gru")
    del model

    curve = []
    phase("BASE_TRAINING_STARTED", "nursing_transformer", max_epochs=text_settings.max_epochs,
          early_stopping_patience=text_settings.early_stopping_patience)
    fitted = fit_transformer_fold(
        prepared=prepared, labels_failure=labels, groups=group_array, patient_ids=patients,
        train_index=train, validation_index=calibration, token_provider=token_provider,
        model_factory=text_factory, settings=text_settings, fold=fold, stage2=stage2,
        progress_callback=progress_for("nursing_transformer", curve), **runtime,
        **checkpoint_arguments("nursing_transformer"))
    phase("BASE_TRAINING_COMPLETE", "nursing_transformer", best_epoch=int(fitted.best_epoch),
          epochs_completed=int(fitted.epochs_completed))
    summaries["nursing_transformer"] = _base_summary(fitted, curve)
    phase("BEST_MODEL_LOADING_STARTED", "nursing_transformer")
    model = text_factory().to(device)
    model.load_state_dict(fitted.best_state)
    del fitted
    phase("FEATURE_EXTRACTION_STARTED", "nursing_transformer")
    extracted["text"] = _extract(model, kind="text", arrays=arrays, indices=selected,
        batch_size=text_settings.batch_size, device=device, token_provider=token_provider,
        precision=runtime["precision"])
    phase("FEATURE_EXTRACTION_COMPLETE", "nursing_transformer")
    phase("TEXT_MASKING_STARTED", "nursing_transformer")
    masked = _extract(model, kind="text", arrays=arrays, indices=evaluation,
        batch_size=text_settings.batch_size, device=device, token_provider=token_provider,
        mask_text=True, precision=runtime["precision"])
    phase("TEXT_MASKING_COMPLETE", "nursing_transformer")
    del model

    structured, text = extracted["structured"], extracted["text"]
    cutoffs = np.asarray([GROUP_CUTOFFS[str(value)] for value in group_array[selected]])
    valid = structured["availability"] & (np.arange(7)[None, :] <= cutoffs[:, None])
    if not valid[np.arange(len(selected)), cutoffs].all():
        raise TrainingContractError("EXPERIMENT_GROUP_CUTOFF_UNAVAILABLE")
    if not valid.any(axis=1).all():
        raise TrainingContractError("EXPERIMENT_NO_COMMON_POD")
    base_logits = np.stack([structured["logits"], text["logits"]], axis=-1)
    # GRU의 첫 관측 이전 logit은 NaN. 임시 head 입력만 0으로 만들고 평가에서 공통 mask한다.
    base_logits = np.where(np.isfinite(base_logits), base_logits, 0).astype(np.float32)
    availability = np.stack([structured["availability"], text["availability"]], axis=-1)
    features = {"structured": torch.from_numpy(structured["features"]),
                "text": torch.from_numpy(text["features"]),
                "base": torch.from_numpy(base_logits),
                "availability": torch.from_numpy(availability)}
    cal_y = torch.from_numpy(labels[calibration])
    cal_valid = torch.from_numpy(valid[:cal_count])
    output = {}

    for name, column in (("structured_gru", 0), ("nursing_transformer", 1)):
        probability = torch.sigmoid(features["base"][cal_count:, :, column]).numpy()
        probability[~valid[cal_count:]] = np.nan
        output[name] = probability.astype(float)

    masked_probability = torch.sigmoid(torch.from_numpy(masked["logits"])).numpy()
    original_probability = output["nursing_transformer"]
    outer_valid = valid[cal_count:]
    difference = np.abs(original_probability[outer_valid] - masked_probability[outer_valid])
    outer_cutoffs = cutoffs[cal_count:]
    outer_rows = np.arange(len(evaluation))
    diagnostic = {
        "scope": "outer_evaluation_diagnostic_not_used_for_selection",
        "mean_absolute_probability_change": float(difference.mean()),
        "evaluated_pod_predictions": int(outer_valid.sum()),
        "group_cutoff_mean_absolute_probability_change": float(np.abs(
            original_probability[outer_rows, outer_cutoffs]
            - masked_probability[outer_rows, outer_cutoffs]).mean()),
    }
    if len(np.unique(labels[evaluation])) == 2:
        diagnostic["masked_group_cutoff_metrics"] = stage2._metrics(
            labels[evaluation], masked_probability[outer_rows, outer_cutoffs])
    summaries["nursing_transformer"]["text_masking_diagnostic"] = diagnostic

    for name in ("late_logistic", "gated_fusion"):
        phase("FUSION_TRAINING_STARTED", name)
        stage2._set_determinism(fusion_settings.seed + fold, torch)
        head = (LogisticFusion() if name == "late_logistic" else GatedFusion(
            structured["features"].shape[2], text["features"].shape[2],
            hidden_dim=fusion_settings.hidden_dim, dropout=fusion_settings.dropout)).to(device)
        generator = torch.Generator().manual_seed(fusion_settings.seed + fold)
        phase_path = (Path(checkpoint_dir) / (name + ".pt")) if checkpoint_dir is not None else None
        binding = training_binding(engine=name, settings=fusion_settings, fold=fold,
            train_index=calibration, validation_index=evaluation,
            array_shapes={"static": static.shape, "dynamic": dynamic.shape,
                          "structured_features": structured["features"].shape,
                          "text_features": text["features"].shape},
            runtime={**runtime, "structured_training": asdict(structured_settings),
                     "text_training": asdict(text_settings)}, context=checkpoint_context)
        saved = None
        if phase_path is not None and phase_path.exists():
            if not resume:
                raise TrainingContractError("FUSION_CHECKPOINT_EXISTS_USE_RESUME")
            saved = load_checkpoint_payload(phase_path)
            if saved.get("binding") != binding:
                raise TrainingContractError("FUSION_CHECKPOINT_BINDING_INVALID")
            head.load_state_dict(saved["model"])

        def save_phase(epoch, done, summary=None):
            if phase_path is not None:
                atomic_torch_save({"binding": binding, "model": head.state_dict(),
                    "optimizer": optimizer.state_dict(), "generator": generator.get_state(),
                    "rng": capture_rng_state(), "epoch": epoch, "completed": done,
                    "losses": losses, "summary": summary}, phase_path)

        def restore_phase():
            if saved is not None:
                optimizer.load_state_dict(saved["optimizer"])
                generator.set_state(saved["generator"])
                restore_rng_state(saved["rng"])
                phase("CHECKPOINT_COMPLETED_REUSED" if saved["completed"] else "CHECKPOINT_RESUMED",
                      name, epoch=saved["epoch"])

        def forward(index):
            values = {key: value[index].to(device) for key, value in features.items()}
            logits = (head(values["base"]) if name == "late_logistic" else head(
                values["structured"], values["text"], values["base"], values["availability"]))
            if logits.shape != (len(index), 7) or not bool(torch.isfinite(logits).all()):
                raise TrainingContractError("FUSION_OUTPUT_INVALID")
            return logits

        losses = list(saved["losses"]) if saved is not None else []
        if name == "late_logistic":
            # 2-logit 선형 결합은 convex 목적함수다. 작은 LR의 짧은 Adam 학습 때문에
            # 미수렴이 비교에 섞이지 않도록 full-calibration LBFGS를 사용한다.
            head.train()
            tolerance_grad, tolerance_change = 1e-7, 1e-9
            optimizer = torch.optim.LBFGS(head.parameters(), lr=1.0,
                max_iter=fusion_settings.late_max_iter, tolerance_grad=tolerance_grad,
                tolerance_change=tolerance_change, line_search_fn="strong_wolfe")
            restore_phase()
            if saved is None:
                save_phase(0, False)
            index = torch.arange(cal_count)

            def objective():
                logits = forward(index)
                target = cal_y[index, None].to(device).expand_as(logits)
                mask = cal_valid[index].to(device)
                raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
                bce = ((raw * mask).sum(1) / mask.sum(1)).mean()
                penalty = 0.5 * fusion_settings.weight_decay * sum(p.square().sum() for p in head.parameters())
                return bce + penalty, bce

            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss, _ = objective()
                if not bool(torch.isfinite(loss)):
                    raise TrainingContractError("FUSION_LOSS_NONFINITE")
                loss.backward()
                if any(not bool(torch.isfinite(p.grad).all()) for p in head.parameters() if p.grad is not None):
                    raise TrainingContractError("FUSION_GRADIENT_NONFINITE")
                losses.append(float(loss.detach().cpu()))
                return loss

            if saved is None or not saved["completed"]:
                optimizer.step(closure)
            optimizer.zero_grad(set_to_none=True)
            final_loss, final_bce = objective()
            final_loss.backward()
            gradient_inf = max(float(p.grad.detach().abs().max().cpu())
                               for p in head.parameters() if p.grad is not None)
            state = optimizer.state[next(iter(head.parameters()))]
            iterations = int(state.get("n_iter", 0))
            convergence = ("GRADIENT_TOLERANCE_MET" if gradient_inf <= tolerance_grad
                           else "MAX_ITER_REACHED" if iterations >= fusion_settings.late_max_iter
                           else "STOPPED_BEFORE_MAX_ITER")
            summaries[name] = {
                "solver": "LBFGS_strong_wolfe", "max_iterations": fusion_settings.late_max_iter,
                "optimizer_iterations": iterations,
                "function_evaluations": int(state.get("func_evals", 0)),
                "initial_objective": losses[0], "final_objective": float(final_loss.detach().cpu()),
                "final_calibration_bce": float(final_bce.detach().cpu()),
                "max_abs_gradient": gradient_inf, "convergence_status": convergence,
                "tolerance_grad": tolerance_grad, "tolerance_change": tolerance_change,
                "objective": "episode_mean_common_pod_bce_plus_half_weight_decay_l2_all_parameters",
            }
            if saved is None or not saved["completed"]:
                save_phase(iterations, True, summaries[name])
            else:
                summaries[name] = saved["summary"]
            if progress_callback:
                progress_callback({"comparison": name, "fold": fold, "epoch": iterations,
                    "solver": "LBFGS_strong_wolfe", "fusion_training_loss": float(final_bce.detach().cpu())})
        else:
            optimizer = torch.optim.Adam(head.parameters(), lr=fusion_settings.learning_rate,
                                         weight_decay=fusion_settings.weight_decay)
            restore_phase()
            if saved is None:
                save_phase(0, False)
            start_epoch = int(saved["epoch"]) + 1 if saved is not None else 1
            for epoch in (range(start_epoch, fusion_settings.epochs + 1)
                          if saved is None or not saved["completed"] else ()):
                head.train()
                order = torch.randperm(cal_count, generator=generator)
                total_loss = 0.0
                for start in range(0, cal_count, fusion_settings.batch_size):
                    index = order[start:start + fusion_settings.batch_size]
                    logits = forward(index)
                    target = cal_y[index, None].to(device).expand_as(logits)
                    mask = cal_valid[index].to(device)
                    raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
                    per_episode = (raw * mask).sum(1) / mask.sum(1)
                    loss = per_episode.mean()
                    if not bool(torch.isfinite(loss)):
                        raise TrainingContractError("FUSION_LOSS_NONFINITE")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), fusion_settings.gradient_clip_norm,
                                                   error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += float(per_episode.detach().sum().cpu())
                losses.append(total_loss / cal_count)
                save_phase(epoch, epoch == fusion_settings.epochs)
                if progress_callback:
                    progress_callback({"comparison": name, "fold": fold, "epoch": epoch,
                                       "fusion_training_loss": losses[-1],
                                       "checkpoint_saved": phase_path is not None})
            summaries[name] = {"solver": "Adam", "epochs_completed": fusion_settings.epochs,
                               "epoch_policy": "fixed_epochs_no_outer_stopping",
                               "calibration_training_loss": losses}
        phase("FUSION_TRAINING_COMPLETE", name)
        phase("FUSION_EVALUATION_STARTED", name)
        head.eval()
        probability = np.full((len(evaluation), 7), np.nan)
        with torch.no_grad():
            for start in range(0, len(evaluation), fusion_settings.batch_size):
                index = torch.arange(cal_count + start, min(cal_count + start + fusion_settings.batch_size,
                                                            len(selected)))
                probability[start:start + len(index)] = torch.sigmoid(forward(index)).cpu().numpy()
        probability[~outer_valid] = np.nan
        if not np.isfinite(probability[outer_rows, outer_cutoffs]).all():
            raise TrainingContractError("EXPERIMENT_GROUP_CUTOFF_UNAVAILABLE")
        output[name] = probability
        summaries[name].update(fit_scope="calibration_partition_within_train_only",
                               base_encoders="frozen_best_calibration_checkpoints")
        phase("FUSION_EVALUATION_COMPLETE", name)
        del head, optimizer
    for info in summaries.values():
        info.update(training_episodes=len(train), calibration_episodes=cal_count,
                    evaluation_episodes=len(evaluation), fold=fold)
    return ExperimentFoldResult(output, summaries)
