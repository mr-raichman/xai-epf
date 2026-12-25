"""What a person types of a project, declared once and read from the declaration.

A project declares each name of its `[project.scripts]`: a name a person types as a
`Command`, a name only another program starts, a hook among them, as a `Program`. A
command's grammar, `<project> [+condition] <subject> [--action [value]]
[--option [value]]...`, holds its conditions, and each subject with its function and
its actions. An action is a function the subject's function calls, named
as its flag, `--for-now` being `for_now`, or as it is declared where it has no flag,
and a name opening with an underscore where only its own module calls it. `run`
reads the words typed against the declaration and calls the function of the subject
typed, with a `Typed` that tells it what was typed.

A copy of the Python praxis's own, in each package that holds it; the copy imports the
`Refusal` of its own package.
"""

from collections.abc import Callable, Sequence
from types import FunctionType
from typing import NamedTuple

from xai_epf import Refusal

# the flags that ask a command for its help, the sector's
HELP = ("-h", "--help")


class Condition(NamedTuple):
    """A word typed after a plus before the subject, changing how the command does."""

    name: str
    does: str
    # the conditions it refuses to be typed with
    against: tuple[str, ...] = ()


class Option(NamedTuple):
    """A flag typed after its action, which alone takes it.

    The options of a subject's own action are typed right after the subject.
    """

    flag: str
    does: str
    # what its value is called; none where it takes no value
    value: str = ""
    # it may be typed with no value
    optional: bool = False
    # it is typed once for each value
    many: bool = False
    # the project's criteria give it its short spelling where another flag shares it
    lettered: bool = False


class Action(NamedTuple):
    """What a subject does, by its flag, or by its own name where it has no flag.

    An action with no flag is the subject's own: the words typed after the subject are
    its values where it names one, and it runs where no action is typed, its options
    typed right after the subject.
    """

    name: str
    does: str = ""
    # what its value is called; none where it takes no value
    value: str = ""
    optional: bool = False
    many: bool = False
    # the subject typed bare runs it
    bare: bool = True
    lettered: bool = False
    options: tuple[Option, ...] = ()


class Subject(NamedTuple):
    """One thing of the project a person acts on, run by its function.

    A subject with no action runs its function, and refuses anything typed after it.
    """

    name: str
    function: Callable[..., bool]
    does: str
    actions: tuple[Action, ...] = ()


class Command(NamedTuple):
    """The grammar of one name of a project's scripts, which a person types.

    `function` is what the name typed bare does, with the conditions typed; where
    there is none the name lists, as `-h` does.
    """

    name: str
    subjects: tuple[Subject, ...]
    conditions: tuple[Condition, ...] = ()
    function: Callable[..., bool] | None = None


class Program(NamedTuple):
    """One name of a project's scripts only another program starts, a hook among them.

    It has no grammar, and the declaration is its name alone.
    """

    name: str


# each action typed by its name, with the values it was typed with
type _Ran = dict[str, tuple[Action, tuple[str, ...]]]
# the values typed for each option typed, by its action's function's name and its
# flag: none where it was typed with no value
type _Given = dict[tuple[str, str], tuple[str, ...]]


class Typed:
    """What was typed: the conditions, and each action to run with its values."""

    def __init__(self, conditions: frozenset[str], ran: _Ran, given: _Given) -> None:
        self.conditions = conditions
        self._ran = {action_function(name): held for name, held in ran.items()}
        self._given = given

    def run(self, action: FunctionType, *handed: object) -> bool:
        """Call the action where it was typed, and return whether it failed.

        It is handed what the caller hands, then the values typed for it where its
        declaration names a value.
        """
        name = action.__name__.removeprefix("_")
        if name not in self._ran:
            return False
        declared, values = self._ran[name]
        return bool(action(*handed, *([values] if declared.value else [])))

    def option(self, action: FunctionType, flag: str) -> tuple[str, ...]:
        """Return the values typed for an option of the action, none where untyped."""
        return self._given.get((action.__name__.removeprefix("_"), flag), ())

    def given(self, action: FunctionType, flag: str) -> bool:
        """Tell whether an option of the action was typed, with a value or with none."""
        return (action.__name__.removeprefix("_"), flag) in self._given


def run(command: Command, words: Sequence[str], *handed: object) -> bool:
    """Run what the words typed name, and return whether it failed.

    Each name typed, a condition, a subject or a flag, is typed whole or by the
    beginning only it has; `-h` or `--help` lists at every level. A refusal where a
    name is none the project knows, where two begin so, or where a value is missing.
    """
    conditions, rest = _split(command.name, command.conditions, words)
    if not rest and command.function is not None:
        return command.function(*handed, Typed(conditions, {}, {}))
    if not rest or _expand(rest[0], HELP):
        _print(command.conditions, command.subjects)
        return False
    subject = _choose(command.name, command.subjects, rest[0])
    typed = _read(command.name, subject.name, subject.actions, conditions, rest[1:])
    if isinstance(typed, _Flags):
        _print_subject(subject.name, subject.does, subject.actions, typed)
        return False
    return subject.function(*handed, typed)


def _split(
    command: str, declared: tuple[Condition, ...], words: Sequence[str]
) -> tuple[frozenset[str], list[str]]:
    """Split the conditions typed before the subject from the words after them.

    A word with a plus is a condition where the command declares any, typed whole or
    by its beginning; a word empty or of spaces alone is none. A refusal where none is
    declared by it, and where two typed refuse each other.
    """
    names = [condition.name for condition in declared]
    rest = list(words)
    typed = []
    while rest and (_blank(rest[0]) or (names and rest[0].startswith("+"))):
        word = rest.pop(0)
        if _blank(word):
            continue
        name = _expand(word[1:], names)
        if name is None:
            raise Refusal(f"{command} has no condition {word!r}")
        typed.append(name)
    for condition in declared:
        _refuse_together(condition.name, condition.against, typed)
    return frozenset(typed), rest


def _refuse_together(name: str, against: tuple[str, ...], typed: list[str]) -> None:
    """Refuse where the condition is typed with one it refuses to be typed with."""
    for other in against:
        if name in typed and other in typed:
            raise Refusal(f"+{name} and +{other} are typed together")


def _choose(command: str, subjects: tuple[Subject, ...], word: str) -> Subject:
    """Choose the subject the word names, typed whole or by its beginning."""
    name = _expand(word, [subject.name for subject in subjects])
    if name is None:
        raise Refusal(f"{command} has no subject {word!r}")
    return next(subject for subject in subjects if subject.name == name)


def _expand(word: str, names: Sequence[str]) -> str | None:
    """Expand a word typed to the one name it begins, None where it begins none.

    A name typed whole is itself, and a word with one dash is not expanded. A refusal
    where it begins two or more names.
    """
    if word in names:
        return word
    if word.startswith("-") and not _long(word):
        return None
    match [name for name in names if name.startswith(word)]:
        case []:
            return None
        case [name]:
            return name
        case found:
            listed = f"{', '.join(found[:-1])} and {found[-1]}"
            raise Refusal(f"{listed} begin with {word}")


class _Flag(NamedTuple):
    """A flag of a subject: its action, and its option where it is one."""

    action: Action
    option: Option | None

    @property
    def declared(self) -> Action | Option:
        return self.action if self.option is None else self.option

    @property
    def spelling(self) -> str:
        return self.action.name if self.option is None else self.option.flag


class _Flags:
    """The flags of a subject's actions and their options, each by its spellings.

    A flag's short spelling is its first letter; where two flags of the subject share
    it, neither has it unless the project's criteria give it to one, and none has
    `-h`, which lists.
    """

    def __init__(self, actions: tuple[Action, ...]) -> None:
        flags = [_Flag(action, None) for action in actions if not _own(action.name)]
        flags += [_Flag(act, option) for act in actions for option in act.options]
        spellings = {flag.spelling for flag in flags}
        letters = [spelling[2] for spelling in spellings]
        lettered = {flag.spelling for flag in flags if flag.declared.lettered}
        self.spelled: dict[str, list[_Flag]] = {}
        for flag in flags:
            self.spelled.setdefault(flag.spelling, []).append(flag)
            letter = flag.spelling[2]
            short = f"-{letter}"
            if short in HELP:
                continue
            if flag.spelling in lettered or letters.count(letter) == 1:
                self.spelled.setdefault(short, []).append(flag)

    def read(
        self, command: str, subject: str, words: list[str]
    ) -> tuple[_Ran, _Given, bool, list[str]]:
        """Read each flag typed with its values, and the words that are no flag.

        An option is typed after its action alone, the subject's own action's right
        after the subject, and a flag that takes a value is typed once for each where
        it takes several; a word empty or of spaces alone is no value. It returns what
        each action typed was typed with, each option typed with its values, whether
        help was typed, and the words that are no flag. A refusal where a word typed
        as a flag names none, and where a flag that takes a value is typed with none.
        """
        ran: _Ran = {}
        given: _Given = {}
        extra: list[str] = []
        helped = False
        current = None
        waiting = None
        for word in words:
            expanded = None if _blank(word) else self.expand(word)
            if waiting is not None:
                flag, waiting = waiting, None
                if expanded is None and not _blank(word):
                    _store(ran, given, flag, word)
                    continue
                if not flag.declared.optional:
                    raise Refusal(_missing(command, subject, flag))
            if _blank(word):
                continue
            if expanded is None and word.startswith("-"):
                raise Refusal(f"{command} {subject} has no flag {word!r}")
            if expanded is None:
                extra.append(word)
            elif expanded in HELP:
                helped = True
            else:
                flag = _choose_flag(self.spelled[expanded], current)
                current = _note(ran, given, current, flag, f"{command} {subject}")
                waiting = flag if flag.declared.value else None
        if waiting is not None and not waiting.declared.optional:
            raise Refusal(_missing(command, subject, waiting))
        return ran, given, helped, extra

    def expand(self, word: str) -> str | None:
        """Expand a flag typed to the spelling it begins, None where it is no flag."""
        if not word.startswith("-"):
            return None
        return _expand(word, [*self.spelled, *HELP])

    def line(self, flag: Action | Option) -> str:
        """Return the flag's line: its spellings, its value and what it does."""
        spellings = [
            each
            for each, named in self.spelled.items()
            if any(one.declared is flag for one in named)
        ]
        value = ""
        if flag.value:
            value = f" [{flag.value}]" if flag.optional else f" <{flag.value}>"
        return f"{', '.join(spellings)}{value}: {flag.does}"


def _choose_flag(named: list[_Flag], current: Action | None) -> _Flag:
    """Choose the flag a spelling names: an action's, or an option after its action.

    Where two actions have an option of one spelling, it is the one of the action
    now typed, the subject's own action's where none is.
    """
    typed = (
        flag
        for flag in named
        if flag.option is None
        or flag.action is current
        or (current is None and _own(flag.action.name))
    )
    return next(typed, named[0])


def _note(
    ran: _Ran, given: _Given, current: Action | None, flag: _Flag, where: str
) -> Action | None:
    """Note the action or option a flag typed names, and return the action now typed.

    An option of the subject's own action typed notes that action as run. A refusal
    where an option is typed after another action than its own, and where an action
    is typed after an option of the subject's own.
    """
    if flag.option is None:
        if current is not None and _own(current.name):
            raise Refusal(
                f"{where}: {flag.action.name} is typed after an option of "
                f"{current.name}, the subject's own action, which runs where no "
                "action is typed"
            )
        # typed again, a flag that takes many keeps the values it has
        ran.setdefault(flag.action.name, (flag.action, ()))
        return flag.action
    if current is not flag.action and not (current is None and _own(flag.action.name)):
        after = flag.action.name
        if _own(after):
            after = "the subject, with no action"
        raise Refusal(f"{where}: {flag.option.flag} is typed after {after}")
    ran.setdefault(flag.action.name, (flag.action, ()))
    given.setdefault((action_function(flag.action.name), flag.option.flag), ())
    return flag.action


def _store(ran: _Ran, given: _Given, flag: _Flag, value: str) -> None:
    """Store a value typed for a flag, after the earlier where it takes many."""
    many = flag.declared.many
    if flag.option is None:
        _, held = ran[flag.action.name]
        ran[flag.action.name] = (flag.action, (*held, value) if many else (value,))
        return
    key = (action_function(flag.action.name), flag.option.flag)
    given[key] = (*given.get(key, ()), value) if many else (value,)


def _missing(command: str, subject: str, flag: _Flag) -> str:
    """Return what a refusal says where a flag typed has no value."""
    return f"{command} {subject}: {flag.spelling} takes a {flag.declared.value}"


def _read(
    command: str,
    subject: str,
    actions: tuple[Action, ...],
    conditions: frozenset[str],
    words: list[str],
) -> Typed | _Flags:
    """Read the words after the subject, its flags where they ask the subject listed.

    The flags typed name the actions to run, the options of the subject's own action
    naming it; with none, the words typed go to the subject's own action where it
    names a value, and the subject typed bare runs the actions assigned to it,
    listing where none is. A refusal where a word names no action.
    """
    flags = _Flags(actions)
    ran, given, helped, extra = flags.read(command, subject, words)
    if helped:
        return flags
    own = next((each for each in actions if _own(each.name)), None)
    if not actions:
        ran = {}
    elif own is not None and own.value and (own.name in ran or (not ran and extra)):
        ran, extra = {**ran, own.name: (own, tuple(extra))}, []
    elif not ran and not extra:
        bare: _Ran = {each.name: (each, ()) for each in actions if each.bare}
        if not bare:
            return flags
        ran = bare
    if extra:
        raise Refusal(f"{command} {subject} has no action {extra[0]!r}")
    return Typed(conditions, ran, given)


def _blank(word: str) -> bool:
    """Tell whether the word is typed empty or of spaces alone, which is no value."""
    return not word.strip()


def _long(word: str) -> bool:
    """Tell whether the word is spelled with two dashes."""
    return word.startswith("--")


def _own(name: str) -> bool:
    """Tell whether the action named is the subject's own, with no flag."""
    return not _long(name)


def action_function(name: str) -> str:
    """Return the name of the function an action is, by its name."""
    return name.removeprefix("--").replace("-", "_")


def _print(conditions: tuple[Condition, ...], subjects: tuple[Subject, ...]) -> None:
    """Print each condition and each subject of the command, with what it does."""
    for condition in conditions:
        print(f"+{condition.name}: {condition.does}")
    for subject in subjects:
        print(f"{subject.name}: {subject.does}")


def _print_subject(
    name: str, does: str, actions: tuple[Action, ...], flags: _Flags
) -> None:
    """Print the subject, then each flag of its actions and options, with its words."""
    print(f"{name}: {does}")
    for action in actions:
        _print_flags(action, flags)


def _print_flags(action: Action, flags: _Flags) -> None:
    """Print the flag of the action where it has one, then each flag of its options.

    The options of the subject's own action stand with the subject's, not indented.
    """
    indent = ""
    if not _own(action.name):
        print(flags.line(action))
        indent = "  "
    for option in action.options:
        print(f"{indent}{flags.line(option)}")
