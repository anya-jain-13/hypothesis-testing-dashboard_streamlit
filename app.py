import streamlit as st
import numpy as np
from scipy.stats import t

def t_test_independent_pooled(a, b, alpha=0.05, alternative="two-sided"):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    n1, n2 = len(a), len(b)
    xbar1, xbar2 = np.mean(a), np.mean(b)
    s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)

    sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)
    se = np.sqrt(sp2 * (1 / n1 + 1 / n2))

    t_cal = (xbar1 - xbar2) / se
    df = n1 + n2 - 2

    if alternative == "two-sided":
        t_crit = t.ppf(1 - alpha / 2, df)
        p_value = 2 * (1 - t.cdf(abs(t_cal), df))
        reject = abs(t_cal) > t_crit

    elif alternative == "greater":
        t_crit = t.ppf(1 - alpha, df)
        p_value = 1 - t.cdf(t_cal, df)
        reject = t_cal > t_crit

    elif alternative == "less":
        t_crit = t.ppf(alpha, df)
        p_value = t.cdf(t_cal, df)
        reject = t_cal < t_crit

    return {
        "t_cal": t_cal,
        "df": df,
        "t_crit": t_crit,
        "p_value": p_value,
        "decision": "reject" if reject else "accept"
    }


def parse_numbers(text: str):
    """
    Accepts numbers separated by commas/spaces/newlines.
    Example: "1, 2  3\n4" -> [1,2,3,4]
    """
    text = text.strip()
    if not text:
        return []
    # Replace commas with spaces, then split
    parts = text.replace(",", " ").split()
    return [float(p) for p in parts]

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Independent Two-Sample t-test (Pooled)", layout="centered")
st.title("Independent Two-Sample t-test (Pooled Variance)")
st.caption("Enter two independent samples. This uses pooled variance (assumes equal population variances).")

with st.expander("ℹ️ Input format help", expanded=False):
    st.write(
        "Enter values separated by **commas**, **spaces**, or **new lines**.\n\n"
        "Example:\n"
        "- Sample A: `12, 15, 14, 11`\n"
        "- Sample B: `10 9 13 8`\n"
    )

col1, col2 = st.columns(2)
with col1:
    sample_a_text = st.text_area("Sample A values", height=160, placeholder="e.g. 12, 15, 14, 11")
with col2:
    sample_b_text = st.text_area("Sample B values", height=160, placeholder="e.g. 10, 9, 13, 8")

st.divider()

col3, col4, col5 = st.columns([1, 1, 1])
with col3:
    alpha = st.number_input("alpha (significance)", min_value=0.0001, max_value=0.5, value=0.05, step=0.01, format="%.4f")
with col4:
    alternative = st.selectbox("Alternative", ["two-sided", "greater", "less"], index=0)
with col5:
    show_stats = st.checkbox("Show sample stats", value=True)

run = st.button("Run t-test", type="primary")

if run:
    try:
        a = parse_numbers(sample_a_text)
        b = parse_numbers(sample_b_text)

        if len(a) < 2 or len(b) < 2:
            st.error("Each sample must have at least **2 values**.")
            st.stop()

        result = t_test_independent_pooled(a, b, alpha=alpha, alternative=alternative)

        st.success("✅ Test completed")

        m1, m2 = np.mean(a), np.mean(b)
        s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)

        # Main metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("t (calculated)", f"{result['t_cal']:.6f}")
        c2.metric("df", f"{result['df']}")
        c3.metric("t (critical)", f"{result['t_crit']:.6f}")
        c4.metric("p-value", f"{result['p_value']:.6g}")

        # Decision
        if result["decision"] == "reject":
            st.error(f"Decision: **REJECT H₀** (alpha={alpha})")
        else:
            st.info(f"Decision: **FAIL TO REJECT / ACCEPT H₀** (alpha={alpha})")

        if show_stats:
            st.subheader("Sample summary")
            st.write(
                {
                    "n1": len(a),
                    "mean1": float(m1),
                    "std1": float(s1),
                    "n2": len(b),
                    "mean2": float(m2),
                    "std2": float(s2),
                }
            )

    except ValueError:
        st.error("Input has invalid values. Please enter only numbers separated by commas/spaces/newlines.")
    except ZeroDivisionError:
        st.error("Standard error became 0 (samples may have zero variance). Try different data.")
    except Exception as e:
        st.error(f"Something went wrong: {e}")