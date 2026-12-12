"""Complete preparation one public five-minute action interval before opening."""
from startup_cooling_guard_policy import StartupCoolingGuardPolicy


class IntervalEndPreparationPolicy(StartupCoolingGuardPolicy):
    def __init__(self,*args,interval_end_preparation=True,**options):
        self.interval_end_preparation=bool(interval_end_preparation)
        super().__init__(*args,**options)

    def reset(self):
        super().reset()
        self.interval_end_zone_calls=0

    def _zone_sensor_band(self,obs,zone,lo,hi):
        # Let the parent initialize its origins/durations at the actual time.
        original=super()._zone_sensor_band(obs,zone,lo,hi)
        if not self.interval_end_preparation or not self.preparing:
            return original
        remaining=self.remaining_hours
        try:
            self.remaining_hours=max(0.,remaining-1./12.)
            shifted=super()._zone_sensor_band(obs,zone,lo,hi)
        finally:
            self.remaining_hours=remaining
        self.interval_end_zone_calls+=int(shifted!=original)
        return shifted
