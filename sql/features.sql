-- Point-in-Time Credit Risk Feature View (PostgreSQL 16)
-- Strictly enforces history.date < application.date_decision (zero look-ahead leakage).
-- Uses analytical window functions (COUNT/SUM/MAX/AVG/LAG OVER) + LATERAL point-in-time joins.

CREATE OR REPLACE VIEW v_credit_features AS
WITH app_window AS (
    SELECT
        a.case_id,
        a.customer_id,
        a.date_decision,
        a.week_num,
        a.loan_amount_kzt,
        a.annuity_kzt,
        a.income_kzt,
        a.tenure_months,
        a.region_kz,
        a.channel,
        a.target,
        -- Strict point-in-time prior application window: RANGE excludes same-day and future rows
        COUNT(*) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.date_decision
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS prior_app_count,
        COUNT(*) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.date_decision
            RANGE BETWEEN INTERVAL '90 days' PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS prior_app_velocity_90d,
        SUM(a.was_approved) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.date_decision
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS prior_approved_sum,
        MAX(a.date_decision) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.date_decision
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS prev_app_date,
        LAG(a.date_decision) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.date_decision, a.case_id
        ) AS lag_app_date
    FROM applications a
),
bureau_ranked AS (
    SELECT
        b.*,
        AVG(b.credit_utilization) OVER (
            PARTITION BY b.customer_id
            ORDER BY b.report_date
            RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW
        ) AS rolling_util_90d_ref
    FROM credit_bureau_history b
)
SELECT
    aw.case_id,
    aw.customer_id,
    aw.date_decision,
    aw.week_num,
    aw.target,
    CAST(aw.loan_amount_kzt AS DOUBLE PRECISION) AS loan_amount_kzt,
    CAST(aw.annuity_kzt AS DOUBLE PRECISION) AS annuity_kzt,
    CAST(aw.income_kzt AS DOUBLE PRECISION) AS income_kzt,
    CAST(aw.tenure_months AS DOUBLE PRECISION) AS tenure_months,
    CAST(aw.annuity_kzt / GREATEST(aw.income_kzt, 1.0) AS DOUBLE PRECISION) AS pti_ratio,
    CAST(aw.loan_amount_kzt / GREATEST(aw.income_kzt, 1.0) AS DOUBLE PRECISION) AS loan_to_income,
    CAST(COALESCE(latest_b.active_loans, 0) AS DOUBLE PRECISION) AS active_loans,
    CAST(COALESCE(latest_b.total_debt_kzt, 0.0) AS DOUBLE PRECISION) AS total_debt_kzt,
    CAST(
        (COALESCE(latest_b.total_debt_kzt, 0.0) + aw.loan_amount_kzt)
        / GREATEST(aw.income_kzt * 12.0, 1.0)
        AS DOUBLE PRECISION
    ) AS dti_ratio,
    CAST(COALESCE(latest_b.credit_utilization, 0.0) AS DOUBLE PRECISION) AS credit_utilization,
    CAST(
        CASE
            WHEN latest_b.credit_utilization IS NOT NULL AND b90.avg_util_90d IS NOT NULL
                THEN latest_b.credit_utilization - b90.avg_util_90d
            ELSE 0.0
        END
        AS DOUBLE PRECISION
    ) AS utilization_trend_90d,
    CAST(COALESCE(latest_b.max_dpd_30d, 0) AS DOUBLE PRECISION) AS bureau_max_dpd_30d,
    CAST(COALESCE(latest_b.max_dpd_180d, 0) AS DOUBLE PRECISION) AS bureau_max_dpd_180d,
    CAST(COALESCE(txn_agg.missed_payments_30d, 0) AS DOUBLE PRECISION) AS missed_payments_30d,
    CAST(COALESCE(txn_agg.missed_payments_90d, 0) AS DOUBLE PRECISION) AS missed_payments_90d,
    CAST(COALESCE(txn_agg.missed_payments_180d, 0) AS DOUBLE PRECISION) AS missed_payments_180d,
    CAST(COALESCE(txn_agg.max_dpd_90d, 0) AS DOUBLE PRECISION) AS max_dpd_90d,
    CAST(COALESCE(txn_agg.max_dpd_180d, 0) AS DOUBLE PRECISION) AS max_dpd_180d,
    CAST(COALESCE(aw.prior_app_count, 0) AS DOUBLE PRECISION) AS prior_app_count,
    CAST(COALESCE(aw.prior_app_velocity_90d, 0) AS DOUBLE PRECISION) AS prior_app_velocity_90d,
    CAST(
        CASE
            WHEN COALESCE(aw.prior_app_count, 0) > 0
                THEN CAST(aw.prior_approved_sum AS DOUBLE PRECISION) / aw.prior_app_count
            ELSE 1.0
        END
        AS DOUBLE PRECISION
    ) AS prior_approval_ratio,
    CAST(
        COALESCE(aw.date_decision - aw.prev_app_date, 999)
        AS DOUBLE PRECISION
    ) AS days_since_prev_app,
    aw.region_kz,
    aw.channel
FROM app_window aw
LEFT JOIN LATERAL (
    SELECT
        br.active_loans,
        br.total_debt_kzt,
        br.max_dpd_30d,
        br.max_dpd_180d,
        br.credit_utilization
    FROM bureau_ranked br
    WHERE br.customer_id = aw.customer_id
      AND br.report_date < aw.date_decision
    ORDER BY br.report_date DESC, br.bureau_id DESC
    LIMIT 1
) latest_b ON TRUE
LEFT JOIN LATERAL (
    SELECT
        AVG(b.credit_utilization) AS avg_util_90d
    FROM credit_bureau_history b
    WHERE b.customer_id = aw.customer_id
      AND b.report_date < aw.date_decision
      AND b.report_date >= (aw.date_decision - INTERVAL '90 days')::date
) b90 ON TRUE
LEFT JOIN LATERAL (
    SELECT
        SUM(
            CASE
                WHEN t.txn_date >= (aw.date_decision - INTERVAL '30 days')::date THEN t.is_missed
                ELSE 0
            END
        ) AS missed_payments_30d,
        SUM(
            CASE
                WHEN t.txn_date >= (aw.date_decision - INTERVAL '90 days')::date THEN t.is_missed
                ELSE 0
            END
        ) AS missed_payments_90d,
        SUM(t.is_missed) AS missed_payments_180d,
        MAX(
            CASE
                WHEN t.txn_date >= (aw.date_decision - INTERVAL '90 days')::date THEN t.days_past_due
                ELSE 0
            END
        ) AS max_dpd_90d,
        MAX(t.days_past_due) AS max_dpd_180d
    FROM payment_transactions t
    WHERE t.customer_id = aw.customer_id
      AND t.txn_date < aw.date_decision
      AND t.txn_date >= (aw.date_decision - INTERVAL '180 days')::date
) txn_agg ON TRUE;
