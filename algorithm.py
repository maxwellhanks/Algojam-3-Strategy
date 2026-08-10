import numpy as np
from sklearn.preprocessing import StandardScaler
import pandas as pd

# ----------------------------- configuration --------------------------------
CONFIG = {
    # UQ Dollar mean reversion
    "UQ_DEADZONE": 0.0,            # fade any deviation from the $100 peg

    # Fintech Token regime switching
    "TOKEN_VOL_WINDOW": 10,        # rolling window (days) for realised vol of diffs
    "TOKEN_VOL_THRESH": 16.0,      # vol above this => volatile regime (momentum)
    "TOKEN_MR_SPAN": 5,            # EMA span for stable-regime mean reversion
    "TOKEN_MOM_SPAN": 3,           # EMA span for volatile-regime momentum

    # Thrifted Jeans Holt's ETS momentum
    "JEANS_ALPHA": 0.2,            # Holt level smoothing
    "JEANS_BETA": 0.2,             # Holt trend smoothing
    "JEANS_SHORT_TH": 0.6,         # short only if smoothed trend < -this

    # Sausage Sizzle regression
    "SIZZLE_MIN_N": 32,            # days of data before refitting (else prior)
    "SIZZLE_THRESH": 0.01,         # |prediction| below this => bullish fallback
    "SIZZLE_FALLBACK_LONG": True,  # weak signal -> ride the long-term uptrend

    # Boat Party seasonal prior
    "BOAT_USE_SHAPE_PRIOR": True,

    # Liferaft minority game
    "LIFERAFT_MODE": "adaptive",   # "adaptive" | "trend" | "flat" | "long" | "short"
    "LIFERAFT_STOP_LOSS": -60000,  # season cumulative own PnL floor -> flat for the year
    "LIFERAFT_FLIP_PNL": -32000,   # rolling own-PnL over FLIP_WINDOW days -> invert stance
    "LIFERAFT_FLIP_WINDOW": 6,
    "LIFERAFT_ALT_WINDOW": 8,      # price moves examined for perfect alternation
    "LIFERAFT_ALT_MIN": 7,         # all 7 transitions flip -> synchronized crowd fast-path
    "LIFERAFT_DAY0": -1,           # day-0 side in trend mode (-1 short, +1 long, 0 flat)
    "LIFERAFT_FLOOR_GUARD": 28000, # at/below this price never short
    "LIFERAFT_MAX_PRICE": 420000,  # go flat above this (budget crowd-out cap)

    # Budget
    "BUDGET": 600000.0,
    "BUDGET_SAFETY": 0.9995,        # a breach zeroes the whole day, so keep margin
    # cut first -> cut last (lowest measured PnL per budget dollar first)
    "CUT_ORDER": ["Bread", "Sausage", "Sausage Sizzle", "MenuDash",
                  "UQ Dollar", "Fintech Token", "Thrifted Jeans",
                  "Boat Party Ticket", "Liferaft Ticket"],
}

# --------------------------- dataset-derived priors --------------------------
# Centered 15-day MA of the provided Boat Party year (the repeating calendar shape).
BOAT_SHAPE = np.array([
    44.900, 44.909, 44.960, 45.039, 45.032, 45.005, 45.014, 45.319, 45.657, 45.989,
    46.247, 46.593, 46.907, 47.239, 47.669, 48.160, 48.599, 49.025, 49.378, 49.899,
    50.379, 50.844, 50.964, 51.097, 51.209, 51.429, 51.580, 51.705, 51.949, 52.118,
    52.227, 52.403, 52.572, 52.821, 52.914, 53.059, 53.203, 53.398, 53.536, 53.765,
    53.897, 54.071, 54.269, 54.280, 54.347, 54.394, 54.446, 54.516, 54.437, 54.349,
    54.215, 54.157, 54.033, 53.946, 53.781, 53.611, 53.279, 52.962, 52.684, 52.369,
    52.099, 51.755, 51.397, 51.009, 50.638, 50.328, 49.949, 49.595, 49.253, 48.925,
    48.657, 48.518, 48.323, 48.169, 47.991, 47.747, 47.578, 47.271, 47.073, 46.943,
    46.750, 46.552, 46.401, 46.239, 46.067, 45.901, 45.687, 45.584, 45.452, 45.265,
    45.119, 44.937, 44.931, 44.940, 44.869, 44.899, 44.893, 44.879, 45.053, 45.237,
    45.367, 45.595, 45.738, 45.824, 46.011, 46.373, 46.704, 46.959, 47.277, 47.595,
    47.935, 48.253, 48.409, 48.313, 48.318, 48.287, 48.277, 48.283, 48.301, 48.144,
    47.817, 47.451, 47.200, 46.905, 46.682, 46.353, 45.933, 45.658, 45.457, 45.149,
    44.856, 44.540, 44.221, 43.955, 43.816, 43.702, 43.591, 43.382, 43.198, 43.039,
    43.012, 43.184, 43.345, 43.472, 43.602, 43.773, 43.905, 43.778, 43.627, 43.471,
    43.265, 43.151, 43.065, 42.881, 42.674, 42.360, 42.001, 41.662, 41.337, 41.025,
    40.701, 40.593, 40.692, 40.784, 40.852, 41.038, 41.179, 41.323, 41.661, 41.939,
    42.297, 42.643, 42.987, 43.339, 43.610, 44.343, 44.935, 45.530, 46.163, 46.870,
    47.434, 48.043, 48.814, 49.401, 50.047, 50.631, 51.217, 51.766, 52.373, 53.032,
    53.234, 53.394, 53.598, 53.743, 53.853, 54.010, 53.981, 53.820, 53.726, 53.552,
    53.437, 53.260, 53.118, 52.778, 52.437, 52.107, 51.788, 51.465, 51.121, 50.814,
    50.360, 50.073, 49.747, 49.411, 49.199, 48.853, 48.549, 48.268, 48.100, 47.999,
    47.878, 47.711, 47.523, 47.422, 47.113, 46.981, 46.867, 46.773, 46.647, 46.417,
    46.262, 46.263, 46.227, 46.223, 46.185, 46.213, 46.224, 46.260, 46.441, 46.784,
    47.104, 47.395, 47.663, 47.981, 48.355, 48.691, 48.873, 49.063, 49.271, 49.469,
    49.647, 49.859, 49.864, 49.743, 49.609, 49.455, 49.253, 49.064, 48.881, 48.464,
    48.149, 47.841, 47.541, 47.135, 46.817, 46.399, 45.922, 45.622, 45.254, 44.875,
    44.502, 44.271, 44.014, 43.707, 43.611, 43.466, 43.284, 43.151, 43.041, 42.886,
    42.963, 43.053, 43.172, 43.360, 43.548, 43.715, 43.841, 43.614, 43.420, 43.251,
    43.058, 42.880, 42.710, 42.557, 42.350, 42.049, 41.714, 41.387, 41.053, 40.761,
    40.471, 40.325, 40.497, 40.648, 40.780, 40.982, 41.179, 41.253, 41.613, 41.959,
    42.245, 42.630, 42.941, 43.277, 43.639, 43.963, 44.087, 44.261, 44.443, 44.590,
    44.725, 44.853, 45.044, 44.999, 45.010, 45.034, 45.001, 45.028, 45.009, 44.903,
    44.907, 44.985, 44.980, 44.993, 45.041, 45.070, 45.120, 45.141, 45.145, 45.165,
    45.095, 45.147, 45.174, 45.158, 45.195, 45.181, 45.135, 45.132, 45.108, 45.159,
    45.111, 45.117, 45.120, 45.117, 45.094, 45.143, 45.065, 45.008, 45.018, 45.025,
    45.032, 44.997, 45.003, 45.041, 44.934
])

# dSizzle(t+1) ~ [1, dBread(t), dSausage(t), dMenuDash(t),
#                  dSizzle(t), dSizzle(t-1)]   (full-year fit)
SIZZLE_DIFF_PRIOR = np.array([
    0.00357746, 0.07612920, 1.67689330, 0.34286205, 0.04754182, 0.07510194
])
# Sizzle(t)   ~ [1, Bread(t-1), Sausage(t-1), EMA8(MenuDash)(t-1)]  (full-year fit)
SIZZLE_LEVEL_PRIOR = np.array([2.25472, 0.06572, 1.95158, 8.85307])

# MenuDash seasonal prior: linear term plus two Fourier harmonics. 141-days
MENUDASH_PERIOD = 141.0
MENUDASH_SEASON_COEFS = np.array([
    1.877692463, -0.000035931, -0.037328359,
    -0.088226040, -0.008569222, 0.000235326,
])


# ------------------------- time-series primitives ----------------------------
def _ema(arr, span):
    # Causal EMA; returns full smoothed array
    a = 2.5 / (span + 1.0)
    out = np.empty(len(arr))
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = a * arr[i] + (1 - a) * out[i - 1]
    return out


def _holt(arr, alpha, beta):
    # Holt's linear method (ETS(A,A,N) / double exp. smoothing)
    level, trend = float(arr[0]), 0.0
    fc = np.empty(len(arr))
    tr = np.empty(len(arr))
    fc[0], tr[0] = level, 0.0
    for i in range(1, len(arr)):
        prev_level = level
        level = alpha * arr[i] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        fc[i] = level + trend
        tr[i] = trend
    return fc, tr


def _menudash_season_value(day):
    # Evaluate compact MenuDash seasonal prior at a calendar day
    c = MENUDASH_SEASON_COEFS
    angle = 2.0 * np.pi * float(day) / MENUDASH_PERIOD
    return (c[0] + c[1] * day + c[2] * np.sin(angle) + c[3] * np.cos(angle)
            + c[4] * np.sin(2.0 * angle) + c[5] * np.cos(2.0 * angle))


class Algorithm():

    # FUNCTION TO SETUP ALGORITHM CLASS
    def __init__(self, positions):
        self.data = {}               # Historical data of all instruments
        self.positionLimits = {}     # Position limits
        self.day = 0                 # Current day
        self.positions = positions
        self.var_model = None
        self.scaler = StandardScaler()
        self.lookback = 1.1
        self.threshold = 0.0005  # Lowered threshold for increased sensitivity
        self.lag_order = 1
        self.var_instruments = ['Sausage', 'Bread', 'Sausage Sizzle']
        # persistent state
        self._liferaft_side = 0
        self._lr_prev_side = 0        # side actually held into today's move
        self._lr_cum = 0.0            # cumulative own liferaft PnL this round
        self._lr_recent = []          # daily own PnL, rolling
        self._lr_stance = 1           # +1 trend-following, -1 contrarian

    def get_current_price(self, instrument):
        # Helper function to fetch current price of an instrument.
        return self.data[instrument][-1]

    ###########################################################################
    #                          BUDGET MANAGEMENT                              #
    ###########################################################################
    def calc_current_total_trade_val(self, positions):
        # Total absolute $ value of a desired-positions dict at current prices.
        return sum(abs(pos) * self.get_current_price(inst)
                   for inst, pos in positions.items())

    def scale_positions(self, positions, factor):
        # Uniformly scale position by factor
        scaled = {}
        for inst, pos in positions.items():
            v = int(pos * factor)          # int() truncates toward zero
            lim = self.positionLimits.get(inst, abs(v))
            scaled[inst] = max(-lim, min(lim, v))
        return scaled

    def adjust_positions_for_budget(self, positions):
        # Adjust positions to stay within daily budget
        cap = CONFIG["BUDGET"] * CONFIG["BUDGET_SAFETY"]
        total = self.calc_current_total_trade_val(positions)
        if total <= cap:
            return positions
        prices = {inst: self.get_current_price(inst) for inst in positions}
        # priority-ordered cuts
        for inst in CONFIG["CUT_ORDER"]:
            if total <= cap:
                break
            if inst not in positions or positions[inst] == 0 or prices[inst] <= 0:
                continue
            excess = total - cap
            cut = min(abs(positions[inst]), int(np.ceil(excess / prices[inst])))
            total -= cut * prices[inst]
            positions[inst] -= cut * (1 if positions[inst] > 0 else -1)
        # paranoia fallback: uniform proportional scaling
        total = self.calc_current_total_trade_val(positions)
        if total > cap:
            positions = self.scale_positions(positions, cap / total)
        return positions

    ###########################################################################
    #                       PER-INSTRUMENT STRATEGIES                         #
    ###########################################################################
    # ------------------------------------------------------------- UQ Dollar
    def pos_uq_dollar(self, limit):
        # Mean reversion to $100 peg with dead-zone
        dev = self.get_current_price("UQ Dollar") - 100.0
        if abs(dev) <= CONFIG["UQ_DEADZONE"]:
            return 0
        return -limit if dev > 0 else limit

    # --------------------------------------------------------- Fintech Token
    def pos_fintech_token(self, limit):
        # Regime-switching
        px = np.asarray(self.data["Fintech Token"], dtype=float)
        n = len(px)
        if n < 3:
            return 0
        w = CONFIG["TOKEN_VOL_WINDOW"]
        d = np.diff(px)
        vol = float(np.std(d[-w:], ddof=1)) if len(d) >= w else 0.0
        if vol <= CONFIG["TOKEN_VOL_THRESH"]:
            # stable -> mean reversion to EMA
            dev = _ema(px, CONFIG["TOKEN_MR_SPAN"])[-1] - px[-1]
            if dev == 0:
                return 0
            return limit if dev > 0 else -limit
        # volatile -> momentum
        e = _ema(px, CONFIG["TOKEN_MOM_SPAN"])
        m = e[-1] - e[-2]
        if m == 0:
            return 0
        return limit if m > 0 else -limit

    # -------------------------------------------------------- Thrifted Jeans
    def pos_jeans(self, limit):
        # Momentum / trend following via Holt's ETS(A,A,N)
        px = np.asarray(self.data["Thrifted Jeans"], dtype=float)
        if len(px) < 5:
            return limit
        _, tr = _holt(px, CONFIG["JEANS_ALPHA"], CONFIG["JEANS_BETA"])
        if tr[-1] < -CONFIG["JEANS_SHORT_TH"]:
            return -limit
        return limit

    # ---------------------------------------------------------- Boat Party
    def pos_boat(self, limit):
        # Seasonal time-series model using BOAT_SHAPE prior, with trailing 
        # window of recent observations to estimate a shape-scaling factor.
        px = np.asarray(self.data["Boat Party Ticket"], dtype=float)
        n = len(px)
        if n < 3:
            return 0
        d = self.day % 365
        use_prior = CONFIG["BOAT_USE_SHAPE_PRIOR"] and n >= 15
        if use_prior:
            w = min(n, 90, d + 1)
            if w >= 15:
                obs = px[-w:]
                sh = BOAT_SHAPE[d - w + 1: d + 1]
                sh_c = sh - sh.mean()
                var = float(sh_c @ sh_c)
                theta = float(sh_c @ (obs - obs.mean())) / var if var > 1e-9 else 1.0
                theta = float(np.clip(theta, 0.4, 2.5))
                level = obs.mean() + theta * (BOAT_SHAPE[d] - sh.mean())
                slope = theta * (BOAT_SHAPE[min(d + 1, 364)] - BOAT_SHAPE[d])
                pred = slope - 0.55 * (px[-1] - level)
            else:
                use_prior = False
        if not use_prior:
            sm = _ema(px, 10)
            pred = 1.2 * (sm[-1] - sm[-2]) - 0.55 * (px[-1] - sm[-1])
        if abs(pred) < 0.02:
            return 0
        return limit if pred > 0 else -limit

    # -------------------------------------------------------- Sausage Sizzle
    def _sizzle_diff_coefs(self):
        # Regression model for Sausage sizzle
        sz = np.asarray(self.data["Sausage Sizzle"], dtype=float)
        if len(sz) < CONFIG["SIZZLE_MIN_N"]:
            return SIZZLE_DIFF_PRIOR
        br = np.asarray(self.data["Bread"], dtype=float)
        sa = np.asarray(self.data["Sausage"], dtype=float)
        md = np.asarray(self.data["MenuDash"], dtype=float)
        dsz, dbr, dsa, dmd = np.diff(sz), np.diff(br), np.diff(sa), np.diff(md)
        y = dsz[1:]
        lag2 = np.r_[0.0, dsz[:-2]]
        X = np.column_stack([
            np.ones(len(y)), dbr[:-1], dsa[:-1], dmd[:-1], dsz[:-1], lag2
        ])
        try:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            return coef
        except np.linalg.LinAlgError:
            return SIZZLE_DIFF_PRIOR

    def pos_sizzle(self, limit):
        # Composite product from sausage, bread, MenuDash, trade sign of
        # regression forecast of tomorrow's move.
        sz = np.asarray(self.data["Sausage Sizzle"], dtype=float)
        if len(sz) < 2:
            return 0
        c = self._sizzle_diff_coefs()
        dbr = self.data["Bread"][-1] - self.data["Bread"][-2]
        dsa = self.data["Sausage"][-1] - self.data["Sausage"][-2]
        dmd = self.data["MenuDash"][-1] - self.data["MenuDash"][-2]
        dsz1 = sz[-1] - sz[-2]
        dsz2 = sz[-2] - sz[-3] if len(sz) >= 3 else 0.0
        component_pred = (c[0] + c[1] * dbr + c[2] * dsa + c[3] * dmd
                          + c[4] * dsz1 + c[5] * dsz2)

        # Blend in a small, fast Holt forecast to react to unobserved inputs.
        holt_fc, _ = _holt(sz, 0.7, 0.2)
        pred = component_pred + 0.30 * (holt_fc[-1] - sz[-1])
        if abs(pred) < CONFIG["SIZZLE_THRESH"]:
            if not CONFIG["SIZZLE_FALLBACK_LONG"]:
                return 0
            # bullish fallback: ride the long-term uptrend unless ETS says down
            _, tr = _holt(np.asarray(sz, dtype=float), 0.3, 0.1)
            return limit if tr[-1] >= 0 else 0
        return limit if pred > 0 else -limit

    # ----------------------------------------------------------------- Bread
    def pos_bread(self, limit):
        # Long-term bullish strategy using Holt's ETS(A,A,N)
        px = np.asarray(self.data["Bread"], dtype=float)
        if len(px) < 8:
            return limit
        forecast, _ = _holt(px, 0.7, 0.2)
        signal = forecast[-1] - px[-1]
        if abs(signal) < 0.01:
            return limit
        return limit if signal > 0 else -limit

    # --------------------------------------------------------------- Sausage
    def pos_sausage(self, limit):
        # Long-term bullish strategy using Holt's ETS(A,A,N)
        px = np.asarray(self.data["Sausage"], dtype=float)
        if len(px) < 5:
            return limit
        _, tr = _holt(px, 0.3, 0.1)
        return limit if tr[-1] > -0.02 else 0

    # -------------------------------------------------------------- MenuDash
    def pos_menudash(self, limit):
        # Time series - mean reversion to sizzle-implied labor cost
        md = np.asarray(self.data["MenuDash"], dtype=float)
        n = len(md)
        if n < 3:
            return 0
        sz = np.asarray(self.data["Sausage Sizzle"], dtype=float)
        br = np.asarray(self.data["Bread"], dtype=float)
        sa = np.asarray(self.data["Sausage"], dtype=float)
        md_sm = _ema(md, 8)
        if n >= 42:
            X = np.column_stack([np.ones(n - 1), br[:-1], sa[:-1], md_sm[:-1]])
            try:
                cl, *_ = np.linalg.lstsq(X, sz[1:], rcond=None)
            except np.linalg.LinAlgError:
                cl = SIZZLE_LEVEL_PRIOR
            if abs(cl[3]) < 1e-6:
                cl = SIZZLE_LEVEL_PRIOR
        else:
            cl = SIZZLE_LEVEL_PRIOR
        labor_tm1 = (sz[-1] - cl[0] - cl[1] * br[-2] - cl[2] * sa[-2]) / cl[3]
        structural_signal = labor_tm1 - md[-1]

        if abs(structural_signal) < 0.01:
            d = self.day % 365
            signal = _menudash_season_value(d + 1) - _menudash_season_value(d)
        else:
            signal = structural_signal
        if abs(signal) < 1e-6:
            return 0
        return limit if signal > 0 else -limit

    # -------------------------------------------------------------- Liferaft
    def pos_liferaft(self, limit):
        mode = CONFIG["LIFERAFT_MODE"]
        if mode in ("flat", "long", "short"):
            side = {"flat": 0, "long": 1, "short": -1}[mode]
            self._liferaft_side = side
            self._lr_prev_side = side
            return side * limit

        px = self.data["Liferaft Ticket"]
        price = px[-1]

        # settle yesterday's ride (own-PnL bookkeeping)
        if len(px) >= 2:
            dp = px[-1] - px[-2]
            pnl = self._lr_prev_side * dp
            self._lr_cum += pnl
            self._lr_recent.append(pnl)
            if len(self._lr_recent) > CONFIG["LIFERAFT_FLIP_WINDOW"]:
                self._lr_recent.pop(0)
        else:
            dp = 0

        if mode == "adaptive":
            # synchronized-crowd fast path: perfect alternation -> contrarian
            moves = [b - a for a, b in zip(px[:-1], px[1:]) if b - a != 0]
            w = CONFIG["LIFERAFT_ALT_WINDOW"]
            if len(moves) >= w:
                recent = moves[-w:]
                flips = sum(1 for a, b in zip(recent[:-1], recent[1:])
                            if (a > 0) != (b > 0))
                if flips >= CONFIG["LIFERAFT_ALT_MIN"]:
                    self._lr_stance = -1
            # stance flip on systematic own losses
            if (len(self._lr_recent) >= CONFIG["LIFERAFT_FLIP_WINDOW"]
                    and sum(self._lr_recent) <= CONFIG["LIFERAFT_FLIP_PNL"]):
                self._lr_stance = -self._lr_stance
                self._lr_recent = []
        stance = self._lr_stance if mode == "adaptive" else 1

        # direction from stance x last move
        if len(px) < 2:
            side = CONFIG["LIFERAFT_DAY0"]
        elif dp == 0:
            side = self._liferaft_side
        else:
            side = stance * (1 if dp > 0 else -1)

        # season stop-loss (adaptive only): flat for the rest of the round
        if mode == "adaptive" and self._lr_cum <= CONFIG["LIFERAFT_STOP_LOSS"]:
            side = 0

        # guards
        if price >= CONFIG["LIFERAFT_MAX_PRICE"]:
            side = 0
        if price <= CONFIG["LIFERAFT_FLOOR_GUARD"]:
            side = 1 if side > 0 else 0        # never short into the floor

        self._liferaft_side = side
        self._lr_prev_side = side
        return side * limit

    ###########################################################################
    #                                 MAIN                                    #
    ###########################################################################
    # RETURN DESIRED POSITIONS IN DICT FORM
    def get_positions(self):
        limits = self.positionLimits
        desired = {inst: 0 for inst in limits}

        desired["UQ Dollar"]         = self.pos_uq_dollar(limits["UQ Dollar"])
        desired["Fintech Token"]     = self.pos_fintech_token(limits["Fintech Token"])
        desired["Thrifted Jeans"]    = self.pos_jeans(limits["Thrifted Jeans"])
        desired["Boat Party Ticket"] = self.pos_boat(limits["Boat Party Ticket"])
        desired["Sausage Sizzle"]    = self.pos_sizzle(limits["Sausage Sizzle"])
        desired["Bread"]             = self.pos_bread(limits["Bread"])
        desired["Sausage"]           = self.pos_sausage(limits["Sausage"])
        desired["MenuDash"]          = self.pos_menudash(limits["MenuDash"])
        desired["Liferaft Ticket"]   = self.pos_liferaft(limits["Liferaft Ticket"])

        # stay inside the daily budget (a breach zeroes the whole day)
        desired = self.adjust_positions_for_budget(desired)

        # engine requires native python ints within limits
        for inst in desired:
            v = int(desired[inst])
            lim = limits[inst]
            desired[inst] = max(-lim, min(lim, v))
        return desired