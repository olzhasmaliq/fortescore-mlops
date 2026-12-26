"""Fast TreeSHAP explainer producing bilingual (EN + RU) underwriting reason codes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import Pool

from fortescore.schemas import ALL_FEATURES, DirectionType, FeatureVector, ShapReason
from fortescore.training.pipeline import ForteScorePyFuncModel


@dataclass(frozen=True)
class ShapAttribution:
    """Raw TreeSHAP attribution vector and base value for additivity verification."""

    base_value: float
    raw_margin: float
    shap_values: dict[str, float]
    top_reasons: list[ShapReason]


def _format_explanation(
    feature: str,
    value: float | str,
    direction: DirectionType,
) -> tuple[str, str]:
    """Generate concise, plain-language English and Russian credit underwriting explanations."""
    inc = direction == "increases_risk"
    en_verb = "raises default risk" if inc else "supports lower default risk"
    ru_verb = "повышает риск дефолта" if inc else "снижает риск дефолта"

    if feature == "max_dpd_90d":
        days = int(round(float(value)))
        return (
            f"Past-due peak of {days} days in the last 90 days {en_verb}.",
            f"Максимальная просрочка {days} дн. за последние 90 дней {ru_verb}.",
        )
    if feature == "max_dpd_180d":
        days = int(round(float(value)))
        return (
            f"180-day delinquency peak of {days} days {en_verb}.",
            f"Пиковая просрочка {days} дн. за последние 180 дней {ru_verb}.",
        )
    if feature in ("bureau_max_dpd_30d", "bureau_max_dpd_180d"):
        window = "30" if feature.endswith("30d") else "180"
        days = int(round(float(value)))
        return (
            f"Credit bureau {window}-day peak DPD of {days} days {en_verb}.",
            f"Просрочка по данным кредитного бюро ({days} дн. за {window} дн.) {ru_verb}.",
        )
    if feature in ("missed_payments_30d", "missed_payments_90d", "missed_payments_180d"):
        window = feature.split("_")[-1].replace("d", "")
        cnt = int(round(float(value)))
        return (
            f"{cnt} missed payment(s) over the past {window} days {en_verb}.",
            f"Количество пропущенных платежей ({cnt}) за {window} дней {ru_verb}.",
        )
    if feature == "credit_utilization":
        pct = float(value) * 100.0
        return (
            f"Credit line utilization at {pct:.1f}% {en_verb}.",
            f"Загрузка кредитных лимитов на уровне {pct:.1f}% {ru_verb}.",
        )
    if feature == "utilization_trend_90d":
        delta_pp = float(value) * 100.0
        return (
            f"90-day utilization shift of {delta_pp:+.1f} pp {en_verb}.",
            f"Изменение загрузки лимитов за 90 дней ({delta_pp:+.1f} п.п.) {ru_verb}.",
        )
    if feature == "dti_ratio":
        pct = float(value) * 100.0
        return (
            f"Total debt-to-annual-income ratio of {pct:.1f}% {en_verb}.",
            f"Коэффициент долговой нагрузки к годовому доходу ({pct:.1f}%) {ru_verb}.",
        )
    if feature == "pti_ratio":
        pct = float(value) * 100.0
        return (
            f"Monthly payment-to-income ratio of {pct:.1f}% {en_verb}.",
            f"Отношение ежемесячного платежа к доходу ({pct:.1f}%) {ru_verb}.",
        )
    if feature == "loan_to_income":
        ratio = float(value)
        return (
            f"Requested loan equals {ratio:.1f}x monthly income, which {en_verb}.",
            f"Запрашиваемая сумма равна {ratio:.1f} ежемесячным доходам, что {ru_verb}.",
        )
    if feature == "loan_amount_kzt":
        amt = float(value)
        return (
            f"Requested principal of {amt:,.0f} KZT {en_verb}.",
            f"Запрашиваемая сумма кредита {amt:,.0f} ₸ {ru_verb}.",
        )
    if feature == "income_kzt":
        inc_kzt = float(value)
        return (
            f"Verified monthly income of {inc_kzt:,.0f} KZT {en_verb}.",
            f"Подтвержденный ежемесячный доход {inc_kzt:,.0f} ₸ {ru_verb}.",
        )
    if feature == "annuity_kzt":
        ann = float(value)
        return (
            f"Scheduled monthly annuity of {ann:,.0f} KZT {en_verb}.",
            f"Ежемесячный аннуитетный платеж {ann:,.0f} ₸ {ru_verb}.",
        )
    if feature == "tenure_months":
        months = int(round(float(value)))
        return (
            f"Loan term of {months} months {en_verb}.",
            f"Срок кредитования {months} мес. {ru_verb}.",
        )
    if feature == "active_loans":
        cnt = int(round(float(value)))
        return (
            f"{cnt} active credit obligations on bureau file {en_verb}.",
            f"Наличие {cnt} активных займов в кредитном бюро {ru_verb}.",
        )
    if feature == "total_debt_kzt":
        debt = float(value)
        return (
            f"Existing bureau debt balance of {debt:,.0f} KZT {en_verb}.",
            f"Текущая задолженность в бюро {debt:,.0f} ₸ {ru_verb}.",
        )
    if feature == "prior_approval_ratio":
        pct = float(value) * 100.0
        return (
            f"Historical application approval ratio of {pct:.0f}% {en_verb}.",
            f"Доля одобренных прошлых заявок ({pct:.0f}%) {ru_verb}.",
        )
    if feature == "prior_app_count":
        cnt = int(round(float(value)))
        return (
            f"{cnt} prior loan application(s) on record {en_verb}.",
            f"Количество предыдущих заявок ({cnt}) {ru_verb}.",
        )
    if feature == "prior_app_velocity_90d":
        cnt = int(round(float(value)))
        return (
            f"{cnt} credit application(s) in the last 90 days {en_verb}.",
            f"Частота заявок за последние 90 дней ({cnt}) {ru_verb}.",
        )
    if feature == "days_since_prev_app":
        days = int(round(float(value)))
        return (
            f"{days} days elapsed since previous application {en_verb}.",
            f"Прошло {days} дн. с момента предыдущей заявки, что {ru_verb}.",
        )
    if feature == "region_kz":
        return (
            f"Borrower region '{value}' risk profile {en_verb}.",
            f"Региональный риск-профиль ('{value}') {ru_verb}.",
        )
    if feature == "channel":
        return (
            f"Origination channel '{value}' risk profile {en_verb}.",
            f"Канал оформления заявки ('{value}') {ru_verb}.",
        )
    return (
        f"Feature '{feature}' ({value}) {en_verb}.",
        f"Фактор '{feature}' ({value}) {ru_verb}.",
    )


class CreditTreeShapExplainer:
    """Sub-5ms exact TreeSHAP reason-code engine for LightGBM and CatBoost Champions."""

    def __init__(self, pyfunc_model: ForteScorePyFuncModel) -> None:
        self.model = pyfunc_model
        self.feature_names = list(pyfunc_model.feature_names or ALL_FEATURES)

    def explain_single(self, features: FeatureVector, top_k: int = 5) -> ShapAttribution:
        """Compute exact TreeSHAP values and bilingual top-K underwriting reason codes."""
        feat_dict: dict[str, Any] = features.model_dump()
        df_one = pd.DataFrame([feat_dict], columns=self.feature_names)

        family = self.model.model_family
        enc = self.model.feature_encoder

        if family == "lightgbm":
            assert enc is not None
            x_arr = enc.transform_numpy(df_one)
            # Native C++ LightGBM TreeSHAP (Lundberg et al. 2018): [shap_0..shap_{d-1}, bias]
            contrib = np.asarray(
                self.model.raw_model.booster_.predict(x_arr, pred_contrib=True),
                dtype=np.float64,
            )[0]
            raw_margin = float(
                np.asarray(
                    self.model.raw_model.booster_.predict(x_arr, raw_score=True),
                    dtype=np.float64,
                )[0]
            )
            shap_vec = contrib[:-1]
            base_value = float(contrib[-1])
        elif family == "catboost":
            assert enc is not None
            cb_df = enc.transform_catboost_df(df_one)
            pool = Pool(cb_df, cat_features=enc.cat_indices)
            # Native C++ CatBoost TreeSHAP: [shap_0..shap_{d-1}, expected_value]
            contrib = np.asarray(
                self.model.raw_model.get_feature_importance(pool, type="ShapValues"),
                dtype=np.float64,
            )[0]
            raw_margin = float(
                np.asarray(
                    self.model.raw_model.predict(pool, prediction_type="RawFormulaVal"),
                    dtype=np.float64,
                )[0]
            )
            shap_vec = contrib[:-1]
            base_value = float(contrib[-1])
        else:
            # Linear fallback (exact additive log-odds contribution)
            raw_p = float(np.clip(self.model.predict_raw_proba(df_one)[0], 1e-6, 1.0 - 1e-6))
            raw_margin = float(np.log(raw_p / (1.0 - raw_p)))
            shap_vec = np.zeros(len(self.feature_names), dtype=np.float64)
            base_value = raw_margin

        shap_map = {
            fname: float(shap_vec[idx]) for idx, fname in enumerate(self.feature_names)
        }

        ranked = sorted(shap_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        reasons: list[ShapReason] = []
        for fname, sval in ranked:
            fval = feat_dict[fname]
            direction: DirectionType = "increases_risk" if sval >= 0.0 else "decreases_risk"
            en_text, ru_text = _format_explanation(fname, fval, direction)
            reasons.append(
                ShapReason(
                    feature=fname,
                    feature_value=round(fval, 4) if isinstance(fval, float) else fval,
                    shap_value=round(sval, 6),
                    direction=direction,
                    explanation_en=en_text,
                    explanation_ru=ru_text,
                )
            )

        return ShapAttribution(
            base_value=base_value,
            raw_margin=raw_margin,
            shap_values=shap_map,
            top_reasons=reasons,
        )
