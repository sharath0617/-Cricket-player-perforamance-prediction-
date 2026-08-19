from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Set, Tuple


ROLES = ("batsman", "bowler", "all-rounder", "wicketkeeper")
DEFAULT_FRANCHISES = ("RCB", "CSK", "MI")


@dataclass
class PerformanceStats:
    matches_played: int
    runs: int
    wickets: int
    strike_rate: float
    economy: float
    recent_form_score: float  # last 5 matches aggregate score (0-100)


@dataclass
class Player:
    player_id: int
    name: str
    role: str
    skills: Set[str]
    stats: PerformanceStats

    @property
    def experience_level(self) -> str:
        return "experienced" if self.stats.matches_played >= 25 else "young"


@dataclass
class CoachRequirements:
    min_roles: Dict[str, int]
    preferred_types: Set[str] = field(default_factory=set)
    preferred_skills: Set[str] = field(default_factory=set)
    experience_preference: str = "balanced"  # young | experienced | balanced
    performance_priority: Dict[str, float] = field(
        default_factory=lambda: {"strike_rate": 1.0, "economy": 1.0, "consistency": 1.0}
    )

    def validate(self, squad_size: int) -> None:
        for role in ROLES:
            self.min_roles.setdefault(role, 0)
        if sum(self.min_roles.values()) > squad_size:
            raise ValueError("Sum of minimum role requirements cannot exceed squad size.")
        if self.experience_preference not in {"young", "experienced", "balanced"}:
            raise ValueError("experience_preference must be young, experienced, or balanced.")


@dataclass
class Team:
    franchise: str
    coach_name: str
    requirements: CoachRequirements
    players: List[Player] = field(default_factory=list)
    reasons: Dict[int, List[str]] = field(default_factory=dict)

    def role_count(self) -> Dict[str, int]:
        counts = {r: 0 for r in ROLES}
        for p in self.players:
            counts[p.role] += 1
        return counts

    def remaining_min_for_role(self, role: str) -> int:
        return max(0, self.requirements.min_roles.get(role, 0) - self.role_count().get(role, 0))


@dataclass
class LuckySpinResult:
    player_name: str
    contenders: List[str]
    winner: str


class FranchiseSquadAllocator:
    """Core system for player registration, matching, allocation, conflict resolution, and reporting."""

    def __init__(self, franchises: Tuple[str, ...] = DEFAULT_FRANCHISES, squad_size: int = 15, seed: Optional[int] = None):
        if tuple(franchises) != DEFAULT_FRANCHISES:
            raise ValueError("This system expects exactly these franchises: RCB, CSK, MI.")
        self.franchises = tuple(franchises)
        self.squad_size = squad_size
        self.rng = random.Random(seed)
        self.players: Dict[int, Player] = {}
        self.teams: Dict[str, Team] = {}
        self._next_player_id = 1
        self.lucky_spin_results: List[LuckySpinResult] = []

    # 1) player registration
    def register_player(
        self,
        name: str,
        role: str,
        skills: List[str],
        matches_played: int,
        runs: int,
        wickets: int,
        strike_rate: float,
        economy: float,
        recent_form_score: float,
    ) -> Player:
        role_norm = role.strip().lower()
        if role_norm not in ROLES:
            raise ValueError(f"Invalid role: {role}. Allowed roles: {', '.join(ROLES)}")
        player = Player(
            player_id=self._next_player_id,
            name=name.strip(),
            role=role_norm,
            skills={s.strip().lower() for s in skills if s.strip()},
            stats=PerformanceStats(
                matches_played=int(matches_played),
                runs=int(runs),
                wickets=int(wickets),
                strike_rate=float(strike_rate),
                economy=float(economy),
                recent_form_score=float(recent_form_score),
            ),
        )
        self.players[player.player_id] = player
        self._next_player_id += 1
        return player

    def set_coach_requirements(self, franchise: str, coach_name: str, requirements: CoachRequirements) -> None:
        if franchise not in self.franchises:
            raise ValueError(f"Unknown franchise: {franchise}")
        requirements.validate(self.squad_size)
        self.teams[franchise] = Team(franchise=franchise, coach_name=coach_name, requirements=requirements)

    # 2) requirement matching
    def requirement_matching(self, franchise: str, player: Player, role_target: Optional[str] = None) -> Tuple[float, List[str]]:
        team = self.teams[franchise]
        req = team.requirements

        sr_norm = min(max(player.stats.strike_rate, 0.0), 250.0) / 250.0
        eco_norm = 1.0 - (min(max(player.stats.economy, 0.0), 15.0) / 15.0)
        form_norm = min(max(player.stats.recent_form_score, 0.0), 100.0) / 100.0
        runs_norm = min(max(player.stats.runs, 0), 1000) / 1000.0
        wickets_norm = min(max(player.stats.wickets, 0), 40) / 40.0

        if player.role in ("batsman", "wicketkeeper"):
            role_perf = 0.45 * form_norm + 0.35 * sr_norm + 0.20 * runs_norm
        elif player.role == "bowler":
            role_perf = 0.45 * form_norm + 0.35 * eco_norm + 0.20 * wickets_norm
        else:
            role_perf = 0.30 * form_norm + 0.20 * sr_norm + 0.20 * eco_norm + 0.15 * runs_norm + 0.15 * wickets_norm

        priority = req.performance_priority
        priority_bonus = (
            sr_norm * priority.get("strike_rate", 1.0)
            + eco_norm * priority.get("economy", 1.0)
            + form_norm * priority.get("consistency", 1.0)
        ) / 3.0

        score = 55.0 * role_perf + 25.0 * priority_bonus
        reasons = [f"Performance score contribution: {score:.2f}"]

        matching_skill_tags = player.skills.intersection(req.preferred_skills.union(req.preferred_types))
        if matching_skill_tags:
            score += min(15.0, len(matching_skill_tags) * 4.0)
            reasons.append(f"Matched preferred tags: {', '.join(sorted(matching_skill_tags))}")

        if req.experience_preference != "balanced":
            if player.experience_level == req.experience_preference:
                score += 8.0
                reasons.append(f"Matches {req.experience_preference} experience preference")
            else:
                score -= 3.0

        shortage_bonus = team.remaining_min_for_role(player.role)
        if shortage_bonus > 0:
            score += 10.0 + 2.0 * shortage_bonus
            reasons.append(f"Fills role shortage: {player.role}")

        if role_target and player.role == role_target:
            score += 12.0
            reasons.append(f"Direct match for required role: {role_target}")

        return score, reasons

    def _best_candidate_for_team(
        self,
        franchise: str,
        unassigned: Set[int],
        role_target: Optional[str] = None,
    ) -> Optional[Tuple[Player, float, List[str]]]:
        best: Optional[Tuple[Player, float, List[str]]] = None
        for player_id in unassigned:
            p = self.players[player_id]
            if role_target and p.role != role_target:
                continue
            score, reasons = self.requirement_matching(franchise, p, role_target=role_target)
            score += self.rng.random() * 1e-6  # deterministic fairness on tie with seed
            if best is None or score > best[1]:
                best = (p, score, reasons)
        return best

    # 3) conflict resolution (lucky spin)
    def conflict_resolution_lucky_spin(
        self,
        player: Player,
        claims: List[Tuple[str, float, List[str]]],
    ) -> Tuple[str, float, List[str]]:
        contenders = [fr for fr, _, _ in claims]
        winner_idx = self.rng.randrange(len(contenders))
        winner = claims[winner_idx]
        self.lucky_spin_results.append(
            LuckySpinResult(
                player_name=player.name,
                contenders=contenders,
                winner=winner[0],
            )
        )
        return winner

    def _assign(self, franchise: str, player: Player, reasons: List[str]) -> None:
        team = self.teams[franchise]
        team.players.append(player)
        team.reasons[player.player_id] = reasons

    # 4) team allocation
    def team_allocation(self) -> None:
        if len(self.teams) != len(self.franchises):
            raise ValueError("All franchises must have a coach and requirements before allocation.")
        if len(self.players) < self.squad_size * len(self.franchises):
            raise ValueError("Not enough players registered to fill all squads.")

        self.lucky_spin_results.clear()
        for team in self.teams.values():
            team.players.clear()
            team.reasons.clear()

        unassigned: Set[int] = set(self.players.keys())

        # Phase A: satisfy minimum role requirements
        while True:
            unmet_exists = False
            claims: Dict[int, List[Tuple[str, float, List[str]]]] = {}

            for franchise, team in self.teams.items():
                if len(team.players) >= self.squad_size:
                    continue
                shortages = sorted(
                    [(r, team.remaining_min_for_role(r)) for r in ROLES],
                    key=lambda x: x[1],
                    reverse=True,
                )
                role_target, shortage = shortages[0]
                if shortage <= 0:
                    continue
                unmet_exists = True
                best = self._best_candidate_for_team(franchise, unassigned, role_target=role_target)
                if not best:
                    continue
                player, score, reasons = best
                claims.setdefault(player.player_id, []).append((franchise, score, reasons))

            if not unmet_exists:
                break
            if not claims:
                raise ValueError("Unable to satisfy minimum role requirements with available players.")

            progress = False
            for player_id, interested in claims.items():
                player = self.players[player_id]
                if len(interested) == 1:
                    winner_franchise, _, winner_reasons = interested[0]
                else:
                    winner_franchise, _, winner_reasons = self.conflict_resolution_lucky_spin(player, interested)
                    winner_reasons = winner_reasons + ["Won Lucky Spin among interested franchises"]
                self._assign(winner_franchise, player, winner_reasons)
                unassigned.remove(player_id)
                progress = True
            if not progress:
                raise ValueError("Allocation stalled while satisfying minimum role requirements.")

        # Phase B: fill to 15 players
        while any(len(team.players) < self.squad_size for team in self.teams.values()):
            claims: Dict[int, List[Tuple[str, float, List[str]]]] = {}
            for franchise, team in self.teams.items():
                if len(team.players) >= self.squad_size:
                    continue
                best = self._best_candidate_for_team(franchise, unassigned, role_target=None)
                if not best:
                    continue
                player, score, reasons = best
                claims.setdefault(player.player_id, []).append((franchise, score, reasons))

            if not claims:
                raise ValueError("Allocation stalled before all squads reached 15 players.")

            for player_id, interested in claims.items():
                player = self.players[player_id]
                if len(interested) == 1:
                    winner_franchise, _, winner_reasons = interested[0]
                else:
                    winner_franchise, _, winner_reasons = self.conflict_resolution_lucky_spin(player, interested)
                    winner_reasons = winner_reasons + ["Won Lucky Spin among interested franchises"]

                if len(self.teams[winner_franchise].players) >= self.squad_size:
                    # winner team already full due to another simultaneous assignment, skip this pick
                    continue
                self._assign(winner_franchise, player, winner_reasons)
                unassigned.remove(player_id)

        self._validate_constraints()

    def _validate_constraints(self) -> None:
        all_player_ids: Set[int] = set()
        for team in self.teams.values():
            if len(team.players) != self.squad_size:
                raise ValueError(f"{team.franchise} does not have exactly {self.squad_size} players.")
            for p in team.players:
                if p.player_id in all_player_ids:
                    raise ValueError(f"Duplicate player detected across teams: {p.name}")
                all_player_ids.add(p.player_id)
            counts = team.role_count()
            for role, required in team.requirements.min_roles.items():
                if counts.get(role, 0) < required:
                    raise ValueError(f"{team.franchise} does not satisfy minimum requirement for {role}.")

    # 5) final squad display
    def final_squad_display(self) -> str:
        lines: List[str] = []
        for franchise in self.franchises:
            team = self.teams[franchise]
            lines.append(f"\n=== {franchise} Squad ({len(team.players)} players) | Coach: {team.coach_name} ===")
            for idx, p in enumerate(team.players, start=1):
                reason = "; ".join(team.reasons.get(p.player_id, []))
                lines.append(
                    f"{idx:02d}. {p.name} | {p.role} | skills={sorted(p.skills)} | "
                    f"M={p.stats.matches_played}, Runs={p.stats.runs}, Wkts={p.stats.wickets}, "
                    f"SR={p.stats.strike_rate}, Eco={p.stats.economy}, Form={p.stats.recent_form_score} | "
                    f"Why selected: {reason}"
                )

        lines.append("\n=== Lucky Spin Results ===")
        if not self.lucky_spin_results:
            lines.append("No conflicts required lucky spin.")
        else:
            for s in self.lucky_spin_results:
                lines.append(
                    f"Player '{s.player_name}' contested by {', '.join(s.contenders)} -> Winner: {s.winner}"
                )
        return "\n".join(lines)

    # Bonus: team strength scoring
    def team_strength_scores(self) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for franchise, team in self.teams.items():
            if not team.players:
                scores[franchise] = 0.0
                continue
            perf_values: List[float] = []
            counts = team.role_count()
            for p in team.players:
                pscore, _ = self.requirement_matching(franchise, p)
                perf_values.append(pscore)
            avg_perf = sum(perf_values) / len(perf_values)
            balance_bonus = 0.0
            for role, required in team.requirements.min_roles.items():
                extra = max(0, counts.get(role, 0) - required)
                balance_bonus += min(extra, 2) * 1.2
            scores[franchise] = round(avg_perf + balance_bonus, 2)
        return scores

    # Bonus: simulate winner
    def simulate_season_winner(self, simulations: int = 1000) -> Dict[str, object]:
        base = self.team_strength_scores()
        wins = {f: 0 for f in self.franchises}
        for _ in range(max(1, simulations)):
            sampled = {f: base[f] + self.rng.gauss(0, 4.0) for f in self.franchises}
            winner = max(sampled, key=sampled.get)
            wins[winner] += 1
        winner = max(wins, key=wins.get)
        probs = {f: round((wins[f] / max(1, simulations)) * 100.0, 2) for f in self.franchises}
        return {"winner": winner, "win_probability_percent": probs, "team_strength": base}


if __name__ == "__main__":
    # Minimal demo usage.
    allocator = FranchiseSquadAllocator(seed=7)
    allocator.set_coach_requirements(
        "RCB",
        "RCB Coach",
        CoachRequirements(
            min_roles={"batsman": 5, "bowler": 4, "all-rounder": 3, "wicketkeeper": 1},
            preferred_types={"aggressive batsman", "finisher"},
            preferred_skills={"power hitter", "death-over specialist"},
            experience_preference="balanced",
            performance_priority={"strike_rate": 1.4, "economy": 0.8, "consistency": 1.2},
        ),
    )
    allocator.set_coach_requirements(
        "CSK",
        "CSK Coach",
        CoachRequirements(
            min_roles={"batsman": 4, "bowler": 5, "all-rounder": 3, "wicketkeeper": 1},
            preferred_types={"spinner", "experienced anchor"},
            preferred_skills={"spinner", "swing bowler"},
            experience_preference="experienced",
            performance_priority={"strike_rate": 1.0, "economy": 1.4, "consistency": 1.3},
        ),
    )
    allocator.set_coach_requirements(
        "MI",
        "MI Coach",
        CoachRequirements(
            min_roles={"batsman": 5, "bowler": 4, "all-rounder": 3, "wicketkeeper": 1},
            preferred_types={"young talent", "death-over specialist"},
            preferred_skills={"power hitter", "yorker specialist"},
            experience_preference="young",
            performance_priority={"strike_rate": 1.3, "economy": 1.1, "consistency": 1.1},
        ),
    )

    # Register exactly 45 players for 3 teams x 15.
    sample_roles = ["batsman"] * 16 + ["bowler"] * 14 + ["all-rounder"] * 10 + ["wicketkeeper"] * 5
    tags_pool = [
        "power hitter",
        "swing bowler",
        "spinner",
        "finisher",
        "death-over specialist",
        "yorker specialist",
        "aggressive batsman",
        "young talent",
        "experienced anchor",
    ]
    demo_rng = random.Random(99)
    for i in range(45):
        role = sample_roles[i]
        allocator.register_player(
            name=f"Player {i+1}",
            role=role,
            skills=demo_rng.sample(tags_pool, k=2),
            matches_played=demo_rng.randint(8, 80),
            runs=demo_rng.randint(100, 900),
            wickets=demo_rng.randint(0, 35),
            strike_rate=round(demo_rng.uniform(105, 190), 2),
            economy=round(demo_rng.uniform(5.5, 10.5), 2),
            recent_form_score=round(demo_rng.uniform(35, 95), 2),
        )

    allocator.team_allocation()
    print(allocator.final_squad_display())
    print("\nTeam Strength:", allocator.team_strength_scores())
    print("Season Simulation:", allocator.simulate_season_winner(simulations=2000))
