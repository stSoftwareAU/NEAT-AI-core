//! C/awk-style `%g` number formatting for commit-friendly scores.

/// Approximate C/awk `printf("%.*g", prec, v)` for commit-friendly scores.
///
/// Non-finite values print as Rust's `Display` does, zero prints as `0`, and
/// `prec` is clamped to at least one significant figure.
pub fn format_g(v: f64, prec: usize) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let prec = prec.max(1);
    let abs = v.abs();
    let exp = abs.log10().floor() as i32;
    // %g: scientific when exp < -4 or exp >= precision.
    if exp < -4 || exp >= prec as i32 {
        let digits = prec.saturating_sub(1);
        let s = format!("{v:.digits$e}");
        return trim_g_scientific(&s);
    }
    let decimals = (prec as i32 - exp - 1).max(0) as usize;
    let s = format!("{v:.decimals$}");
    trim_trailing_zeros_and_dot(&s)
}

fn trim_g_scientific(s: &str) -> String {
    // "1.23000e-6" → "1.23e-06" (C/awk printf %g style, two-digit exponent).
    let Some((mant, exp)) = s.split_once('e') else {
        return s.to_string();
    };
    let mant = trim_trailing_zeros_and_dot(mant);
    let exp_i: i32 = exp.parse().unwrap_or(0);
    format!("{mant}e{exp_i:+03}")
}

/// Trim trailing zeros after a decimal point, and the point itself if bare.
///
/// A string with no `.` is returned unchanged.
pub fn trim_trailing_zeros_and_dot(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    let mut out = s.to_string();
    while out.ends_with('0') {
        out.pop();
    }
    if out.ends_with('.') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_g_matches_awk_style_sigfigs() {
        assert_eq!(format_g(0.345153229634, 6), "0.345153");
        assert_eq!(format_g(3.2e-6, 3), "3.2e-06");
        assert_eq!(format_g(0.1, 6), "0.1");
    }

    #[test]
    fn format_g_prints_non_finite_values_as_display_does() {
        assert_eq!(format_g(f64::NAN, 6), "NaN");
        assert_eq!(format_g(f64::INFINITY, 6), "inf");
        assert_eq!(format_g(f64::NEG_INFINITY, 6), "-inf");
    }

    #[test]
    fn format_g_prints_zero_as_a_bare_zero() {
        assert_eq!(format_g(0.0, 6), "0");
        assert_eq!(format_g(-0.0, 3), "0");
    }

    #[test]
    fn format_g_keeps_the_sign_of_negative_values() {
        // exp = -1, decimals = 6 - (-1) - 1 = 6 → "-0.500000" → trimmed.
        assert_eq!(format_g(-0.5, 6), "-0.5");
        // exp = -5 < -4 → scientific, 2 digits: "-1.23e-5" → "-1.23e-05".
        assert_eq!(format_g(-0.00001234, 3), "-1.23e-05");
    }

    #[test]
    fn format_g_goes_scientific_once_the_exponent_reaches_the_precision() {
        // exp = 6 >= prec 6 → "{:.5e}" = "1.23457e6" → "1.23457e+06".
        assert_eq!(format_g(1234567.0, 6), "1.23457e+06");
        // exp = 5 < 6 → fixed, decimals = 0 → "123456".
        assert_eq!(format_g(123456.0, 6), "123456");
        // exp = 3 >= prec 3, mantissa 1.00 trims to "1" → "1e+03".
        assert_eq!(format_g(1000.0, 3), "1e+03");
    }

    #[test]
    fn format_g_clamps_precision_to_one_figure() {
        // prec 0 behaves as 1: exp = 0 >= 1 is false, decimals = 0 → "3".
        assert_eq!(format_g(3.2, 0), "3");
    }

    #[test]
    fn trim_trailing_zeros_and_dot_trims_only_after_a_point() {
        assert_eq!(trim_trailing_zeros_and_dot("1.500"), "1.5");
        assert_eq!(trim_trailing_zeros_and_dot("2.000"), "2");
        assert_eq!(trim_trailing_zeros_and_dot("100"), "100");
        assert_eq!(trim_trailing_zeros_and_dot("0.0"), "0");
    }
}
