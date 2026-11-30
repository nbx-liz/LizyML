"""Usage: probe.py <case>   (cwd = repo root, PYTHONPATH = repo root)"""
import copy, os, sys, shutil, logging, warnings
sys.path.insert(0, os.getcwd())
import optuna
from lizyml import Model
from lizyml.tuning.study_lineage import read_study_lineage
from tests.test_tuning._resume_helpers import fast_config, frame, SPACE, space_of
optuna.logging.set_verbosity(optuna.logging.WARNING)

AUDIT = os.path.dirname(os.path.abspath(__file__))
def storage(case):
    p = os.path.join(AUDIT, f"{case}.db")
    if os.path.exists(p): os.remove(p)
    return f"sqlite:///{p}"

def trials(url):
    s = optuna.load_study(study_name="s", storage=url)
    return [(t.number, t.state.name, t.params, t.system_attrs.get("fixed_params")) for t in s.trials]

def lin(url):
    l = read_study_lineage(url, "s")
    return l.state, l.open_round, [(r.round, r.status, r.n_trials, r.n_finished) for r in l.rounds]

def starts(url):
    from tests.test_tuning._resume_helpers import round_record
    out = {}
    s = optuna.load_study(study_name="s", storage=url)
    for k in range(1, 6):
        try: out[k] = round_record(s, k).start_trial
        except KeyError: break
    return out

def show(tag, url):
    print(f"  [{tag}] trials(number,state,params,fixed)=")
    for t in trials(url): print("     ", t)
    print(f"  [{tag}] lineage={lin(url)} round_start_trials={starts(url)}")

def round1(case, n=2):
    url = storage(case)
    cfg = fast_config(n_trials=n)
    Model(cfg, data=frame()).tune(storage=url, study_name="s")
    return url, cfg

def resume(url, cfg, n=1, **kw):
    m = Model(cfg, data=frame())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = m.tune(resume=True, storage=url, study_name="s", n_trials=n, **kw)
            print("  resume ok; result trials rounds:", [(t.number if hasattr(t,'number') else None, t.round) for t in r.trials])
        except Exception as e:
            print("  EXC", type(e).__name__, getattr(e, "code", None), str(e)[:300])
    print("  warnings:", [str(x.message)[:200] for x in w])

case = sys.argv[1]
if case == "q1a":
    url, cfg = round1(case)
    optuna.load_study(study_name="s", storage=url).enqueue_trial({"num_leaves": 5, "learning_rate": 0.1})
    show("before resume", url)
    resume(url, cfg, 1)
    show("after resume", url)
elif case == "q1b":
    url, cfg = round1(case)
    optuna.load_study(study_name="s", storage=url).enqueue_trial({"num_leaves": 5, "learning_rate": 0.1})
    sp = space_of(cfg); sp["max_depth"] = {"type": "int", "low": 3, "high": 5}
    resume(url, cfg, 1, space=sp)
    show("after resume space=+max_depth", url)
elif case.startswith("q2m_"):
    kind = case[4:]
    fixed = {"outside": {"num_leaves": 50, "learning_rate": 0.1},
             "unknown": {"num_leaves": 5, "learning_rate": 0.1, "zzz": 1},
             "missing": {"num_leaves": 5},
             "lroutside": {"num_leaves": 5, "learning_rate": 0.9}}[kind]
    url, cfg = round1(case)
    optuna.load_study(study_name="s", storage=url).enqueue_trial(fixed)
    resume(url, cfg, 1)
    show("after resume", url)
elif case == "q4":
    url, cfg = round1(case)
    s = optuna.load_study(study_name="s", storage=url)
    for lr in (0.07, 0.08, 0.09): s.enqueue_trial({"num_leaves": 5, "learning_rate": lr})
    show("before", url)
    resume(url, cfg, 1); show("after resume #1", url)
    resume(url, cfg, 1); show("after resume #2", url)
elif case == "q5a":
    # enqueue during round 1's only trial (public optuna API inside the objective), n_trials=1
    real = Model._build_tune_objective

    def build(self, **kw):
        obj = real(self, **kw)

        def wrapped(trial):
            if trial.number == 0:
                trial.study.enqueue_trial({"num_leaves": 5, "learning_rate": 0.1})
            return obj(trial)

        return wrapped

    Model._build_tune_objective = build
    url = storage(case)
    cfg = fast_config(n_trials=1)
    Model(cfg, data=frame()).tune(storage=url, study_name="s")
    Model._build_tune_objective = real
    show("after round 1 (WAITING left by in-round enqueue)", url)
    resume(url, cfg, 2)
    show("after resume n=2", url)
elif case == "q5b":
    # Tuner.tune with n_trials=0 + enqueue_params
    from lizyml.tuning.tuner import Tuner
    from lizyml.tuning.search_space import parse_space

    url, cfg = round1(case, 2)
    dims = parse_space(space_of(cfg))
    s = optuna.load_study(study_name="s", storage=url)
    try:
        Tuner(dims, n_trials=0, storage=url, study_name="s").tune(
            lambda t: 0.0,
            enqueue_params={"num_leaves": 5, "learning_rate": 0.1},
            study=s,
        )
    except Exception as e:
        print("  Tuner.tune n_trials=0 EXC", type(e).__name__, getattr(e, "code", None), str(e)[:200])
    show("after Tuner.tune(n_trials=0, enqueue_params)", url)
elif case == "q5c":
    url, cfg = round1(case, 2)
    s = optuna.load_study(study_name="s", storage=url)
    try:
        s.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.WAITING))
        print("  add_trial(WAITING) accepted")
    except Exception as e:
        print("  add_trial(WAITING) EXC", type(e).__name__, str(e)[:200])
    show("after", url)
