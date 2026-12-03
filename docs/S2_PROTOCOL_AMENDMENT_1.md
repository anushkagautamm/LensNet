# S2 Protocol — Amendment 1 (τ_low cap)

- **Amends:** `docs/S2_PROTOCOL.md` (sha256 `bdb82d825ce18b289b5b5c95689f4c222763e435c4e4fca1a14a318e74b6d9dd`), §3.4. The original file is unchanged.
- **Written:** 2026-11-13T21:12Z. This was after the first uncertainty run and before any re-run, bundle or drift result.
- **Trigger:** a logical defect in a pre-registered rule, not a disappointing metric. The protocol's own instruction applies: "a wrong rule is recorded and a new protocol written" (§ Rules).

## 1. What happened

In the first run (`data/metadata/s2_uncertainty_run1_prereg_rule.json`, sha256 `ecb34959…d26b`), both cross-fit directions gave **τ_atk = 0 and τ_low = 0**:

- **Why τ_atk = 0.** τ_atk is "the smallest threshold for which ≤ 0.05% of Benign flows land in `known_attack`". The calibration halves contain about 77,600 benign flows, so the budget is 38 flows. Fewer benign flows than that ever receive a single-attack conformal set, so the budget never binds and the smallest threshold is 0.
- **Why τ_low = 0.** The rule says "if τ_low would exceed τ_atk, it is set to τ_atk", so τ_low also became 0.
- **Effect.** The `benign` tier needs A < 0, which is impossible. It is empty, and 99.3% of benign flows go to `uncertain`.

As written, the rule leaves the benign tier empty whenever the false-alarm budget does not bind. The run is kept and reported as the **pre-registered-rule result**.

## 2. Amended rule (A1)

- **τ_atk:** unchanged.
- **τ_low:** the smallest threshold for which ≤ 1% of Benign flows have A ≥ τ_low. This part is unchanged. **The cap at τ_atk applies only when the 0.05% budget binds**, meaning more eligible benign flows exist than the budget allows, so τ_atk > 0.
- **When the budget does not bind**, τ_atk = 0 and τ_low is not capped. In that case the cap has no protective role. `benign` and `known_attack` are already disjoint, because their conformal sets differ ({Benign} versus one attack class). The cap existed to keep the grey zone [τ_low, τ_atk) ordered, and that zone only means something when τ_atk is a real score level.

## 3. Alternatives considered and rejected

- **Remove the cap entirely.** This is a larger change than the defect needs.
- **Give τ_atk a floor such as 0.5.** This would be a new number that was not pre-registered.

## 4. What does not change

All other §2–§4 rules, settings, selections and acceptance criteria are unchanged. The val_select choices (scorer CP, calibrator C0, conformal marginal@0.01) were all made before this amendment. No further change to any threshold rule is allowed on the basis of S2 results.

If A1 still misses a target, the miss is reported. Both results are reported side by side: the pre-registered rule and A1.

The S2 bundle uses A1 and records the literal-rule thresholds as well. The bundle is not activated.
