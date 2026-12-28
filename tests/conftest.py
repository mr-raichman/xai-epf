"""Which generated inputs a property is tried on, in a cycle and at the audit."""

from hypothesis import HealthCheck, settings

# in a cycle: drawn from a fixed seed, the same at every run, so that a cycle's result
# stays deterministic. python-praxis ends each property's run, once every way through
# its operation ran and every kind of value its drawing allows was given: no number
# here says how many. No clock decides a result: no deadline, and no health check by
# how long drawing took
settings.register_profile(
    "cycle",
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
# at the audit: many inputs, drawn anew at each, as many as Teo chose, for now
settings.register_profile(
    "audit",
    max_examples=5_000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
# the cycle's is loaded first, and the audit's by --hypothesis-profile=audit
settings.load_profile("cycle")
