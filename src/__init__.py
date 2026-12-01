"""EV Cross-Country Trip & Fast-Charger State-Space Optimizer.

Package layout (one concern per module):

* ``geo``               - great-circle geometry primitives (pure functions).
* ``models``            - domain classes with enforced invariants.
* ``afdc_cleaning``     - raw AFDC API records -> cleaned tabular rows.
* ``data_loader``       - committed CSV snapshot -> ``ChargingStation`` objects.
* ``cities``            - curated catalog of major U.S. cities.
* ``routing_distance``  - road-distance model (circuity-adjusted) + optional OSRM.
* ``spatial_index``     - custom 2-D KD-tree and brute-force baseline.
* ``simulation``        - continuous state-of-charge physics for a charging plan.
* ``router``            - State-Space Dijkstra optimizer and greedy baseline.
* ``oracle``            - exhaustive 0/1/2-stop search used to falsify the router.
* ``trip_planner``      - corridor candidate selection + end-to-end planning.
* ``corridor_analysis`` - charger-desert / resilience analytics.
* ``benchmarks``        - measured timing and optimality evidence (CLI).
"""
