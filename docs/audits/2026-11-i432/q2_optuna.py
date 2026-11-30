import warnings, logging, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("optuna").propagate = True

def obj(t):
    x = t.suggest_float("x", 0.0, 1.0)
    k = t.suggest_int("k", 1, 5)
    c = t.suggest_categorical("c", ["a", "b"])
    return x + k

def run(label, fixed):
    s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    s.enqueue_trial(fixed)
    t0 = s.trials[0]
    print(f"--- {label}: fixed={fixed}")
    print("  before optimize: state", t0.state.name, "params", t0.params, "system_attrs", dict(t0.system_attrs), "distributions", t0.distributions)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            s.optimize(obj, n_trials=1)
        except Exception as e:
            print("  EXC", type(e).__name__, e)
    t = s.trials[0]
    print("  after: state", t.state.name, "params", t.params, "value", t.value)
    print("  warnings:", [str(x.message) for x in w])

run("i outside float", {"x": 5.0, "k": 2, "c": "a"})
run("i outside int", {"x": .5, "k": 99, "c": "a"})
run("ii name not in space", {"x": .5, "k": 2, "c": "a", "zzz": 7})
run("iii cat not in choices", {"x": .5, "k": 2, "c": "q"})
run("iv missing name", {"x": .5})
