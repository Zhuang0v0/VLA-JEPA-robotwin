"""Narrow eval-process-only fix for cuRobo's batch IK/GRAPH_FAIL alias.

No imports or files in site-packages are changed. Call install() explicitly in
the evaluation process, with a SHA256 of the reviewed installed method source.
Unknown source hashes or control-flow shapes fail closed. The two changes are
cloning MotionGenResult's IK mask and storing the terminal goalset-index metadata.
"""
import ast
import copy
import hashlib
import inspect
import json
import textwrap
import types

METHOD = '_plan_from_solve_state_batch'
PATCH_ID = 'eval_curobo_batch_clone_terminal_goalset_v2'
_MARKER = '_eval_curobo_graph_alias_patch'
_GOALSET_HELPER = '_eval_curobo_terminal_goalset_index_v2'
REVIEWED_SOURCE_SHA256 = 'b07337ed2d3a5b08bf3cc5533227be6dddf46b92c2b912ffd915ee2fb24bb734'
REVIEWED_MODULE_SHA256 = '348ee2fa858b1d651a70fa2b2b5a5d4e240ea724b7817d7769473c3f7a7e46e8'
REVIEWED_SOURCES = frozenset({REVIEWED_SOURCE_SHA256})
REVIEWED_TRAJOPT_RESULT_SHA256 = 'ba16aa929939169e4fd5be82bb1933c7397b6202141f8fc1bb9f279c7e72128a'
REVIEWED_BEST_SELECT_SHA256 = 'a662edc5bc1049c799027b68fc0e3f3a63a51e34de6b2601e758c115c54da9db'


class PatchRefused(RuntimeError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_hash(function):
    # marshal's reference/intern flags can change after creating a function.
    # Hash a canonical representation, including nested code and constants.
    def constant(value):
        if isinstance(value, types.CodeType):
            return code(value)
        if isinstance(value, bytes):
            return {'bytes': value.hex()}
        if isinstance(value, tuple):
            return {'tuple': [constant(v) for v in value]}
        if isinstance(value, frozenset):
            return {'frozenset': sorted((constant(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))}
        return {'type': type(value).__name__, 'value': repr(value)}
    def code(value):
        return dict(bytecode=value.co_code.hex(), constants=[constant(v) for v in value.co_consts],
                    names=value.co_names, varnames=value.co_varnames, freevars=value.co_freevars,
                    cellvars=value.co_cellvars, argcount=value.co_argcount,
                    posonlyargcount=value.co_posonlyargcount, kwonlyargcount=value.co_kwonlyargcount,
                    flags=value.co_flags, nlocals=value.co_nlocals, stacksize=value.co_stacksize,
                    exceptiontable=getattr(value, 'co_exceptiontable', b'').hex())
    return digest(json.dumps(code(function.__code__), sort_keys=True, separators=(',', ':')).encode())


def shape(node):
    return ast.dump(node, include_attributes=False)


def expression(source):
    return shape(ast.parse(source, mode='eval').body)


def statement(source):
    return shape(ast.parse(source).body[0])


def terminal_goalset_index(value, batch_size, num_trajopt_seeds):
    """Match installed jit_trajopt_best_select's terminal-index metadata.

    The reviewed all-solutions branch retains [B,H] while the selected branch
    returns [B]. For this batch path one trajopt seed makes every row one query.
    No success flags, trajectories, metrics or original tensors are modified.
    """
    if value is None:
        return None
    dimensions = getattr(value, 'ndim', None)
    if dimensions not in (1, 2) or value.shape[0] != batch_size or batch_size <= 0:
        raise PatchRefused('Unexpected goalset_index batch or rank')
    if dimensions == 1:
        return value
    if value.shape[1] <= 0 or num_trajopt_seeds != 1:
        raise PatchRefused('Expected nonempty time-axis metadata with one trajopt seed')
    return value[..., -1]


def transform(source):
    """Validate the known source and change only IK-mask/goal-index metadata."""
    tree = ast.parse(textwrap.dedent(source))
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or
            tree.body[0].name != METHOD or tree.body[0].decorator_list):
        raise PatchRefused('Expected one undecorated cuRobo batch method')
    function = tree.body[0]
    result_calls = [n for n in ast.walk(function) if isinstance(n, ast.Call) and
                    isinstance(n.func, ast.Name) and n.func.id == 'MotionGenResult']
    if (len(result_calls) != 1 or not result_calls[0].args or
            shape(result_calls[0].args[0]) != expression('ik_result.success') or
            any(k.arg == 'success' for k in result_calls[0].keywords)):
        raise PatchRefused('Expected exactly one MotionGenResult(ik_result.success, ...)')
    call = result_calls[0]
    parents = {child: parent for parent in ast.walk(function) for child in ast.iter_child_nodes(parent)}
    assignment = parents[call]
    if not (isinstance(assignment, ast.Assign) and len(assignment.targets) == 1 and
            isinstance(assignment.targets[0], ast.Name) and assignment.targets[0].id == 'result'):
        raise PatchRefused('Expected result assignment at the reviewed constructor')
    graph_branches = [n for n in ast.walk(function) if isinstance(n, ast.If) and
                      shape(n.test) == expression('graph_success > 0')]
    expected = (
        statement('result.success[:] = False'),
        statement('result.success = result.success[:, 0]'),
        statement('result.status = MotionGenStatus.GRAPH_FAIL'),
    )
    if (len(graph_branches) != 1 or len(graph_branches[0].orelse) < 4 or
            tuple(shape(n) for n in graph_branches[0].orelse[:3]) != expected):
        raise PatchRefused('Missing the reviewed GRAPH_FAIL in-place mask mutation')
    invalid = graph_branches[0].orelse[3]
    if (not isinstance(invalid, ast.If) or shape(invalid.test) != expression('not graph_result.valid_query') or
            not any(isinstance(n, ast.Return) and n.value is not None and
                    shape(n.value) == expression('result') for n in invalid.body)):
        raise PatchRefused('Unexpected GRAPH_FAIL invalid-query return branch')
    fallback = statement('self._trajopt_goal_config[ik_result.success] = goal_config')
    if sum(shape(n) == fallback for n in ast.walk(function)) != 1:
        raise PatchRefused('Missing the reviewed trajectory-optimization fallback assignment')
    zero_ik = [n for n in ast.walk(function) if isinstance(n, ast.If) and
               shape(n.test) == expression('ik_success == 0')]
    if len(zero_ik) != 1 or statement('result.status = MotionGenStatus.IK_FAIL') not in {
            shape(n) for n in zero_ik[0].body} or not any(
            isinstance(n, ast.Return) and n.value is not None and shape(n.value) == expression('result')
            for n in zero_ik[0].body):
        raise PatchRefused('Unexpected native zero-IK return branch')
    goalset_assignment = statement('result.goalset_index = traj_result.goalset_index')
    goalset_nodes = [n for n in ast.walk(function) if shape(n) == goalset_assignment]
    if len(goalset_nodes) != 1:
        raise PatchRefused('Expected one result.goalset_index assignment from traj_result')
    replacement = ast.Call(func=ast.Attribute(value=copy.deepcopy(call.args[0]), attr='clone',
                                             ctx=ast.Load()), args=[], keywords=[])
    call.args[0] = ast.copy_location(replacement, call.args[0])
    goalset = goalset_nodes[0]
    goalset.value = ast.copy_location(ast.Call(func=ast.Name(id=_GOALSET_HELPER, ctx=ast.Load()),
        args=[goalset.value, ast.Attribute(value=ast.Name(id='solve_state', ctx=ast.Load()),
              attr='batch_size', ctx=ast.Load()),
              ast.Attribute(value=ast.Name(id='solve_state', ctx=ast.Load()),
                            attr='num_trajopt_seeds', ctx=ast.Load())], keywords=[]), goalset.value)
    ast.fix_missing_locations(tree)
    return tree


def install(motion_gen_class=None, *, expected_source_sha256=REVIEWED_SOURCE_SHA256):
    """Install only in this process; return auditable hashes, or refuse.

    expected_source_sha256 must come from the inspected, reviewed source, not
    an automatically trusted hash computed by a launcher at installation time.
    Supplying a class is useful for offline contract tests.
    """
    if motion_gen_class is None:
        from curobo.wrap.reacher.motion_gen import MotionGen
        motion_gen_class = MotionGen
    if (not isinstance(expected_source_sha256, str) or len(expected_source_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in expected_source_sha256)):
        raise PatchRefused('A reviewed method-source SHA256 is required')
    if expected_source_sha256 not in REVIEWED_SOURCES:
        raise PatchRefused('Requested source hash is not in the reviewed allowlist')
    original = getattr(motion_gen_class, METHOD)
    marker = getattr(original, _MARKER, None)
    if marker is not None:
        if (marker.get('patch_id') != PATCH_ID or marker.get('source_sha256') != expected_source_sha256 or
                marker.get('patched_code_sha256') != code_hash(original) or
                marker.get('goalset_helper_code_sha256') != code_hash(terminal_goalset_index) or
                original.__globals__.get(_GOALSET_HELPER) is not terminal_goalset_index):
            raise PatchRefused('Existing patch metadata or code hash differs')
        return dict(marker, already_installed=True)
    if not inspect.isfunction(original) or original.__closure__:
        raise PatchRefused('Expected a Python method without captured closure variables')
    source = inspect.getsource(original)
    source_sha256 = digest(source.encode('utf-8'))
    if source_sha256 != expected_source_sha256:
        raise PatchRefused('Installed cuRobo method differs from the reviewed source hash')
    tree = transform(source)
    patched_source = ast.unparse(tree)+'\n'
    filename = '<'+PATCH_ID+':'+source_sha256+'>'
    compiled = compile(tree, filename, 'exec', dont_inherit=True)
    # Compile without executing annotations/decorators/default expressions. Use
    # original defaults/annotations and a private copy of its globals. No module
    # namespace in site-packages is changed to inject the helper.
    candidates = [c for c in compiled.co_consts if isinstance(c, types.CodeType) and c.co_name == METHOD]
    if len(candidates) != 1:
        raise PatchRefused('Could not isolate the patched method code object')
    namespace = dict(original.__globals__)
    namespace[_GOALSET_HELPER] = terminal_goalset_index
    patched = types.FunctionType(candidates[0], namespace, original.__name__,
                                 original.__defaults__, original.__closure__)
    patched.__kwdefaults__ = original.__kwdefaults__
    patched.__annotations__ = dict(original.__annotations__)
    patched.__qualname__ = original.__qualname__
    patched.__module__ = original.__module__
    patched.__doc__ = original.__doc__
    metadata = dict(patch_id=PATCH_ID, method=METHOD, source_sha256=source_sha256,
                    original_code_sha256=code_hash(original), patched_code_sha256=code_hash(patched),
                    patched_source_sha256=digest(patched_source.encode('utf-8')),
                    original_source_file=inspect.getsourcefile(original),
                    original_source_line=original.__code__.co_firstlineno,
                    mutation='Clone IK mask; normalize goalset_index time-axis to terminal metadata',
                    goalset_helper_code_sha256=code_hash(terminal_goalset_index),
                    reviewed_trajopt_result_sha256=REVIEWED_TRAJOPT_RESULT_SHA256,
                    reviewed_best_select_sha256=REVIEWED_BEST_SELECT_SHA256,
                    process_only=True, installed_package_changed=False)
    setattr(patched, _MARKER, metadata)
    setattr(motion_gen_class, METHOD, patched)
    return dict(metadata, already_installed=False)


if __name__ == '__main__':
    # A read-only source audit is useful before explicitly authorizing a hash.
    from curobo.wrap.reacher.motion_gen import MotionGen
    method = getattr(MotionGen, METHOD)
    source = inspect.getsource(method)
    transform(source)
    print(json.dumps(dict(state='SOURCE_PATTERN_MATCHED_NOT_PATCHED', method=METHOD,
                         source_sha256=digest(source.encode('utf-8')),
                         code_sha256=code_hash(method), source_file=inspect.getsourcefile(method)), indent=2))
