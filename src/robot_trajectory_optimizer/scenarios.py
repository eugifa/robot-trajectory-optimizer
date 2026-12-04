from .geometry import Scenario


SCENARIOS: dict[str, Scenario] = {
    scenario.name: scenario
    for scenario in (
        Scenario(
            name="open-approach",
            start=(0.8, 1.15, 0.0),
            goal=(7.8, 3.25),
            bounds=(0.0, 8.6, 0.0, 4.2),
            obstacles=(),
            seed_points=((0.8, 1.15), (3.15, 1.10), (5.70, 2.85), (7.8, 3.25)),
        ),
        Scenario(
            name="offset-gate",
            start=(0.8, 2.25, 0.0),
            goal=(8.5, 2.25),
            bounds=(0.0, 9.3, 0.0, 4.5),
            obstacles=((3.35, 1.55, 0.64), (5.90, 3.04, 0.45)),
            seed_points=(
                (0.8, 2.25),
                (2.60, 2.22),
                (4.65, 2.30),
                (6.70, 2.16),
                (8.5, 2.25),
            ),
        ),
        Scenario(
            name="blocked-passage",
            start=(0.8, 1.75, 0.0),
            goal=(6.2, 1.75),
            bounds=(0.0, 7.0, 0.0, 3.5),
            obstacles=((3.5, 1.75, 1.25),),
            seed_points=((0.8, 1.75), (2.4, 2.10), (4.6, 2.10), (6.2, 1.75)),
        ),
    )
}
