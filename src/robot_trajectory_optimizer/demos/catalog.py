import tomllib
from importlib.resources import files

from ..planning.geometry import Scenario


def _load_scenarios() -> dict[str, Scenario]:
    scenarios = {}
    for path in sorted(files(__package__).joinpath("scenarios").iterdir(), key=lambda path: path.name):
        if not path.name.endswith(".toml"):
            continue
        with path.open("rb") as source:
            data = tomllib.load(source)
        name = path.name.removesuffix(".toml")
        scenarios[name] = Scenario(
            name=name,
            start=tuple(data["start"]),
            goal=tuple(data["goal"]),
            bounds=tuple(data["bounds"]),
            obstacles=tuple(map(tuple, data.get("obstacles", ()))),
            walls=tuple(map(tuple, data.get("walls", ()))),
        )
    return scenarios


SCENARIOS = _load_scenarios()
