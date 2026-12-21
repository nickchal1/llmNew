"""
Pluggable evaluation harness.

A task is any subclass of evals.base.Task registered under a name:

    from evals import register
    from evals.base import MultipleChoiceTask

    @register("my_quiz")
    class MyQuiz(MultipleChoiceTask):
        def examples(self):
            yield {"context": "2 + 2 =", "choices": [" 3", " 4"], "label": 1}

Tasks are selected by spec strings: "name" or "name:arg" (the arg goes to the task's constructor), e.g.
    hellaswag, lambada, val_loss:fineweb, mc:data/my_mc.jsonl, ppl:data/notes.jsonl, gen:data/qa.jsonl
Third-party tasks live in any .py file loaded with --plugin path/to/tasks.py (it just has to call register).
"""
import importlib.util
import json
import os
import time

from .base import EvalContext, GenerationTask, MultipleChoiceTask, PerplexityTask, Task

TASKS = {}


def register(name):
    def deco(cls):
        if name in TASKS and TASKS[name] is not cls:
            raise ValueError(f"task {name!r} registered twice")
        TASKS[name] = cls
        cls.task_name = name
        return cls
    return deco


def load_plugin(path):
    """import a .py file so its @register calls run"""
    spec = importlib.util.spec_from_file_location(f"eval_plugin_{os.path.basename(path)[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_task(spec: str) -> Task:
    name, _, arg = spec.partition(":")
    if name not in TASKS:
        raise SystemExit(f"unknown task {name!r}; available: {', '.join(sorted(TASKS))}")
    cls = TASKS[name]
    return cls(arg) if arg else cls()


def run_tasks(model, specs, ctx: EvalContext):
    """run each task, return {task_spec: {metric: value, ...}}; the model's train/eval mode is restored"""
    was_training = model.training
    model.eval()
    results = {}
    try:
        for spec in specs:
            task = build_task(spec)
            t0 = time.time()
            ctx.log(f"== {spec}")
            metrics = task.run(model, ctx)
            metrics["seconds"] = round(time.time() - t0, 1)
            results[spec] = metrics
            ctx.log("   " + " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))
    finally:
        model.train(was_training)
    return results


def write_results(path, results, meta):
    with open(path, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)


from . import tasks  # noqa: E402,F401  (registers the built-in tasks)
