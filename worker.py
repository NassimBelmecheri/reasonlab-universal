"""Disposable worker for evaluating generated Python functions.

Linux hosts use resource limits plus seccomp when libseccomp is available.
Other hosts use a restricted AST/import surface; this is a compatibility
sandbox, not a hostile-code security boundary.
"""
import ast
import builtins
import json
import os
import sys
import tempfile

try:
    import resource
except ImportError:
    resource = None

try:
    import ctypes as ct
except ImportError:
    ct = None


ALLOWED_MODULES = {
    "bisect",
    "collections",
    "functools",
    "heapq",
    "itertools",
    "math",
    "re",
    "statistics",
}
FORBIDDEN_NAMES = {
    "__builtins__",
    "__loader__",
    "__package__",
    "__spec__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "input",
    "open",
}
SAFE_BUILTINS = {
    name: getattr(
        builtins,
        name,
    )
    for name in (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    )
}


class SafetyError(ValueError):
    pass


def _guard_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if level or root not in ALLOWED_MODULES:
        raise SafetyError(f"import blocked: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def validate_source(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                raise SafetyError("relative imports are blocked")
            names = [alias.name for alias in node.names]
            module = node.module if isinstance(node, ast.ImportFrom) else None
            for name in names:
                root = (module or name).split(".", 1)[0]
                if root not in ALLOWED_MODULES:
                    raise SafetyError(f"import blocked: {root}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise SafetyError(f"name blocked: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SafetyError("dunder attribute access is blocked")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_NAMES:
                raise SafetyError(f"call blocked: {node.func.id}")
    return tree


def restrict():
    if resource is None or ct is None or os.name != "posix":
        return "soft"
    try:
        for key, value in (
            (resource.RLIMIT_AS, 192 << 20),
            (resource.RLIMIT_CPU, 2),
            (resource.RLIMIT_FSIZE, 1 << 20),
            (resource.RLIMIT_CORE, 0),
        ):
            resource.setrlimit(key, (value, value))
        lib = ct.CDLL("libseccomp.so.2")
        lib.seccomp_init.restype = ct.c_void_p
        context = ct.c_void_p(lib.seccomp_init(0))
        if not context:
            return "soft"
        allowed = (
            b"read write close fstat brk mmap mremap munmap mprotect futex "
            b"clock_gettime exit exit_group rt_sigreturn sigaltstack getpid"
        )
        for name in allowed.split():
            number = lib.seccomp_syscall_resolve_name(name)
            if number >= 0 and lib.seccomp_rule_add(context, 0x7FFF0000, number, 0):
                return "soft"
        if lib.seccomp_load(context):
            return "soft"
        return "strong"
    except (AttributeError, OSError, RuntimeError):
        return "soft"


def run():
    data = json.load(sys.stdin)
    sandbox = restrict()
    try:
        source = data["code"]
        validate_source(source)
        code = compile(source, "<proposal>", "exec")
        result = []
        for value in data["inputs"]:
            namespace = {
                "__builtins__": {
                    **SAFE_BUILTINS,
                    "__import__": _guard_import,
                }
            }
            exec(code, namespace)
            solve = namespace.get("solve")
            if not callable(solve):
                raise ValueError("solve(x) was not defined")
            result.append(solve(value))
        encoded = json.dumps(
            {"values": result, "sandbox": sandbox},
            allow_nan=False,
        )
        if len(encoded) > 500000:
            raise ValueError("output too large")
        print(encoded)
    except BaseException as exc:
        print(
            json.dumps(
                {
                    "error": type(exc).__name__ + " " + str(exc)[:200],
                    "sandbox": sandbox,
                }
            )
        )


run()
sys.stdout.flush()
os._exit(0)
