from evals.readability import fk_grade


def test_fk_grade_orders_simple_below_technical():
    kid = "Scientists found a new way to charge a battery. It is very fast. You could use it soon."
    expert = (
        "Bias-factorised convolutional architectures disentangle enzymatic sequence preferences "
        "from transcription-factor-mediated accessibility, substantially improving footprint "
        "resolution relative to contemporaneous computational methodologies."
    )
    assert fk_grade(kid) < 4 and fk_grade(expert) > 16
    assert fk_grade("") == 0.0
