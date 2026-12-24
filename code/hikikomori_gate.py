from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple


@dataclass
class HikikomoriMonitorState:
    solo_start_time: Optional[datetime] = None
    continuous_solo_hours: float = 0.0
    consecutive_solo_days: float = 0.0
    sedentary_hours: float = 0.0
    total_distance_m: float = 0.0
    last_xy: Optional[Tuple[float, float]] = None
    reset_count: int = 0


class OccupancyGatedCSIEngine:
    """
    Runs D1 (HAR), D2 (Physiological), and D3 (Spatial) ONLY when person_count == 1.
    When person_count > 1, outputs only person_count and resets the isolation timer.
    Restarts accumulation once person_count returns to 1.
    """

    def __init__(self, alert_days_threshold: float = 7.0, min_daily_roam_m: float = 15.0):
        self.alert_days_threshold = alert_days_threshold
        self.min_daily_roam_m = min_daily_roam_m
        self.state = HikikomoriMonitorState()

    def step(
        self,
        timestamp: datetime,
        person_count: int,
        dt_hours: float,
        d1_activity: Optional[str] = None,
        d2_physio: Optional[str] = None,
        d3_xy: Optional[Tuple[float, float]] = None,
        d3_room: Optional[str] = None,
    ) -> Dict[str, object]:
        # Case 1: Visitor / multiple people present -> gate off CSI heads, show count, reset loneliness
        if person_count > 1:
            if self.state.solo_start_time is not None or self.state.continuous_solo_hours > 0:
                self.state.reset_count += 1
            self.state = HikikomoriMonitorState(reset_count=self.state.reset_count)
            return {
                "timestamp": timestamp.isoformat(),
                "mode": "MULTI_PERSON_GATED",
                "person_count": person_count,
                "csi_active": False,
                "loneliness_active": False,
                "continuous_solo_hours": 0.0,
                "consecutive_solo_days": 0.0,
                "note": f"Visitor detected (person_count={person_count}); CSI D1/D2/D3 suspended and isolation timer reset.",
            }

        # Case 2: Empty home (owner went outside) -> reset isolation timer
        if person_count == 0:
            if self.state.solo_start_time is not None or self.state.continuous_solo_hours > 0:
                self.state.reset_count += 1
            self.state = HikikomoriMonitorState(reset_count=self.state.reset_count)
            return {
                "timestamp": timestamp.isoformat(),
                "mode": "EMPTY_HOME",
                "person_count": 0,
                "csi_active": False,
                "loneliness_active": False,
                "continuous_solo_hours": 0.0,
                "consecutive_solo_days": 0.0,
                "note": "Owner outside (person_count=0); isolation timer reset.",
            }

        # Case 3: Single person (owner alone, person_count == 1) -> run D1, D2, D3 & track isolation
        if self.state.solo_start_time is None:
            self.state.solo_start_time = timestamp

        self.state.continuous_solo_hours += dt_hours
        self.state.consecutive_solo_days = self.state.continuous_solo_hours / 24.0

        if d1_activity and d1_activity.lower() in {"sit", "lie", "sitting", "lying", "stationary"}:
            self.state.sedentary_hours += dt_hours

        if d3_xy is not None:
            if self.state.last_xy is not None:
                dx = d3_xy[0] - self.state.last_xy[0]
                dy = d3_xy[1] - self.state.last_xy[1]
                self.state.total_distance_m += (dx * dx + dy * dy) ** 0.5
            self.state.last_xy = d3_xy

        sedentary_ratio = self.state.sedentary_hours / max(self.state.continuous_solo_hours, 1e-6)
        avg_daily_roam = self.state.total_distance_m / max(self.state.consecutive_solo_days, 1.0)

        risk_level = "NORMAL"
        if self.state.consecutive_solo_days >= self.alert_days_threshold and (
            sedentary_ratio > 0.80 or avg_daily_roam < self.min_daily_roam_m
        ):
            risk_level = "HIGH_HIKIKOMORI_RISK"
        elif self.state.consecutive_solo_days >= 3.0:
            risk_level = "ELEVATED_SOLO_DURATION"

        return {
            "timestamp": timestamp.isoformat(),
            "mode": "SOLO_CSI_ACTIVE",
            "person_count": 1,
            "csi_active": True,
            "d1_har": d1_activity,
            "d2_physio": d2_physio,
            "d3_room": d3_room,
            "d3_xy": d3_xy,
            "continuous_solo_hours": round(self.state.continuous_solo_hours, 2),
            "consecutive_solo_days": round(self.state.consecutive_solo_days, 2),
            "sedentary_ratio": round(sedentary_ratio, 3),
            "total_roam_m": round(self.state.total_distance_m, 2),
            "risk_level": risk_level,
            "reset_count": self.state.reset_count,
        }


if __name__ == "__main__":
    engine = OccupancyGatedCSIEngine(alert_days_threshold=7.0)
    t0 = datetime(2026, 12, 1, 8, 0)

    # Simulate 8 continuous days alone with low movement
    for step_idx in range(8):
        out = engine.step(
            timestamp=t0 + timedelta(days=step_idx),
            person_count=1,
            dt_hours=24.0,
            d1_activity="sitting",
            d2_physio="normal_respiration",
            d3_xy=(2.1, 1.8),
            d3_room="miniLab",
        )
    print("After 8 continuous solo days:", out)

    # Visitor arrives (person_count = 2) -> CSI gated, loneliness resets
    visit_out = engine.step(timestamp=t0 + timedelta(days=8, hours=1), person_count=2, dt_hours=1.0)
    print("Visitor arrives:", visit_out)

    # Visitor leaves -> person_count returns to 1 and tracking restarts from 0
    restart_out = engine.step(
        timestamp=t0 + timedelta(days=8, hours=2),
        person_count=1,
        dt_hours=1.0,
        d1_activity="walking",
        d2_physio="normal_respiration",
        d3_xy=(3.5, 2.4),
        d3_room="miniLab",
    )
    print("Back to 1 person (restarted):", restart_out)
