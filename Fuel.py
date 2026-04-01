class FuelModule:
    # Structured data: { "EngineName": [(RPM, ml_min), ...] }
    ENGINE_DATA = {
        "DA35":  [(1500, 4), (3000, 6), (4000, 8), (5000, 8.5), (7500, 28)],
        "DA50":  [(1500, 8), (3000, 12), (4000, 16), (5000, 24), (7000, 38)],
        "DA60":  [(1500, 8), (3000, 12), (4000, 16), (5000, 24), (6400, 42)],
        "DA70":  [(1500, 6.5), (3000, 12), (4000, 13), (5000, 26), (6750, 54)],
        "DA85":  [(1500, 12), (3000, 18), (4000, 24), (5000, 36), (6400, 66)],
        "DA100": [(1500, 12), (3000, 32), (4000, 48), (5000, 64), (6100, 80)],
        "DA120": [(1500, 16), (3000, 34), (4000, 52), (5000, 66), (6700, 82)],
        "DA150L":[(1500, 16), (3000, 24), (4000, 72), (5000, 96), (6100, 112)],
        "DA170": [(1500, 20), (3000, 40), (4000, 80), (5000, 100), (6200, 116)],
        "DA215": [(1500, 18), (3000, 64), (4000, 88), (5000, 128), (5500, 144)],
    }

    @classmethod
    def get_consumption(cls, engine_name, rpm):
        """
        Returns the fuel consumption in ml/min for a given engine and RPM.
        Interpolates linearly between known data points.
        """
        if engine_name not in cls.ENGINE_DATA:
            raise ValueError(f"Engine '{engine_name}' not found in database.")

        points = cls.ENGINE_DATA[engine_name]
        rpms = [p[0] for p in points]
        rates = [p[1] for p in points]

        # Handle out-of-bounds (Clamping)
        if rpm <= rpms[0]: return rates[0]
        if rpm >= rpms[-1]: return rates[-1]

        # Find interpolation interval
        for i in range(len(rpms) - 1):
            if rpms[i] <= rpm <= rpms[i+1]:
                x0, x1 = rpms[i], rpms[i+1]
                y0, y1 = rates[i], rates[i+1]
                
                # Linear interpolation formula
                return y0 + (rpm - x0) * (y1 - y0) / (x1 - x0)

# Example usage:
if __name__ == "__main__":
    engine = "DA70"
    target_rpm = 4500
    consumption = FuelModule.get_consumption(engine, target_rpm)
    print(f"{engine} at {target_rpm} RPM: {consumption:.2f} ml/min")