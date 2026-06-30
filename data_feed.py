from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict

import pandas as pd

from config import CONFIG, DataConfig
from indicators import normalize_ohlcv, resample_ohlcv
from logger import get_logger

log = get_logger(__name__)


class MarketDataFeed(ABC):
    @abstractmethod
    def get_closed_candles(self, timeframe: str, bars: int) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_tick(self) -> Dict[str, float]:
        raise NotImplementedError

    def get_open_positions(self) -> list[Dict[str, Any]]:
        return []

    def place_market_order(self, signal: Any, lot_size: float) -> Dict[str, Any]:
        return {"ok": False, "reason": "Live MT5 trading is not available for this feed"}

    def get_multi_timeframe(self, bars: int = 1500) -> Dict[str, pd.DataFrame]:
        base = self.get_closed_candles("1m", bars)
        return {tf: (base if tf == "1m" else resample_ohlcv(base, tf)) for tf in CONFIG.timeframes.all}


class MT5Feed(MarketDataFeed):
    TF_MAP = {}

    def __init__(self, config: DataConfig = CONFIG.data):
        self.config = config
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError("MetaTrader5 package is not installed") from exc
        self.mt5 = mt5
        self.TF_MAP = {
            "1m": mt5.TIMEFRAME_M1,
            "5m": mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "1h": mt5.TIMEFRAME_H1,
        }
        if not mt5.initialize():
            raise RuntimeError(
                f"MT5 initialize failed: {mt5.last_error()}. "
                "Open MetaTrader 5, login to your broker, then restart this bot."
            )
        self.symbol = self._select_symbol()
        log.info("MT5 feed initialized for %s", self.symbol)

    def _select_symbol(self) -> str:
        for symbol in self.config.mt5_symbol_candidates:
            info = self.mt5.symbol_info(symbol)
            if info is not None:
                self.mt5.symbol_select(symbol, True)
                return symbol
        discovered = self.discover_symbols()
        suffix = f" Broker matching symbols found: {discovered}" if discovered else " No broker XAU/GOLD matching symbols found."
        raise RuntimeError(f"No valid MT5 XAUUSD symbol found among {self.config.mt5_symbol_candidates}.{suffix}")

    def discover_gold_symbols(self) -> list[str]:
        return self.discover_symbols()

    def discover_symbols(self) -> list[str]:
        symbols = self.mt5.symbols_get()
        if symbols is None:
            return []
        terms = ("XAU", "GOLD")
        return [s.name for s in symbols if any(term in s.name.upper() for term in terms)]

    def get_closed_candles(self, timeframe: str, bars: int) -> pd.DataFrame:
        tf = self.TF_MAP[timeframe.lower()]
        rates = self.mt5.copy_rates_from_pos(self.symbol, tf, 1, bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 returned no rates for {self.symbol} {timeframe}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = normalize_ohlcv(df)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df

    def get_multi_timeframe(self, bars: int = 1500) -> Dict[str, pd.DataFrame]:
        return {tf: self.get_closed_candles(tf, bars) for tf in CONFIG.timeframes.all}

    def get_tick(self) -> Dict[str, float]:
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            last = self.get_closed_candles("1m", 2)["close"].iloc[-1]
            return {"bid": last, "ask": last, "spread": 0.0, "time": datetime.now(timezone.utc).timestamp()}
        return {
            "bid": float(tick.bid),
            "ask": float(tick.ask),
            "spread": float((tick.ask - tick.bid) * 10),
            "time": float(tick.time),
        }

    def get_open_positions(self) -> list[Dict[str, Any]]:
        positions = self.mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return []
        rows: list[Dict[str, Any]] = []
        for position in positions:
            direction = "BUY" if int(position.type) == self.mt5.POSITION_TYPE_BUY else "SELL"
            rows.append({
                "ticket": int(position.ticket),
                "direction": direction,
                "symbol": str(position.symbol),
                "entry": float(position.price_open),
                "current_sl": float(position.sl) if position.sl else None,
                "tp1_price": None,
                "take_profit": float(position.tp) if position.tp else None,
                "live_pnl": round(float(position.profit), 2),
                "volume": float(position.volume),
                "status": "MT5_OPEN",
                "strategy_agent": "MT5",
                "opened_at": datetime.fromtimestamp(position.time, tz=timezone.utc).isoformat(),
                "source": "mt5",
            })
        return rows

    def place_market_order(self, signal: Any, lot_size: float) -> Dict[str, Any]:
        if not CONFIG.data.mt5_live_trading_enabled:
            return {"ok": False, "reason": "MT5 live trading disabled. Set MT5_LIVE_TRADING_ENABLED=true to send real orders."}

        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return {"ok": False, "reason": "No MT5 tick available for order entry"}

        order_type = (
            self.mt5.ORDER_TYPE_BUY
            if str(signal.direction.value) == "BUY"
            else self.mt5.ORDER_TYPE_SELL
        )
        price = float(tick.ask if order_type == self.mt5.ORDER_TYPE_BUY else tick.bid)
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": float(lot_size),
            "type": order_type,
            "price": price,
            "sl": float(signal.stop_loss),
            "tp": float(signal.take_profit),
            "deviation": int(CONFIG.data.mt5_order_deviation_points),
            "magic": int(CONFIG.data.mt5_magic),
            "comment": str(CONFIG.data.mt5_order_comment)[:31],
            "type_time": self.mt5.ORDER_TIME_GTC,
        }

        result = None
        attempted: list[Dict[str, Any]] = []
        for filling in (self.mt5.ORDER_FILLING_IOC, self.mt5.ORDER_FILLING_FOK, self.mt5.ORDER_FILLING_RETURN):
            request["type_filling"] = filling
            result = self.mt5.order_send(request)
            if result is None:
                attempted.append({"filling": filling, "result": f"None: {self.mt5.last_error()}"})
                continue
            result_dict = result._asdict() if hasattr(result, "_asdict") else {"retcode": getattr(result, "retcode", None)}
            attempted.append({"filling": filling, "result": result_dict})
            if int(result.retcode) in {self.mt5.TRADE_RETCODE_DONE, self.mt5.TRADE_RETCODE_PLACED}:
                break

        if result is None:
            return {"ok": False, "reason": f"MT5 order_send returned None: {self.mt5.last_error()}"}

        result_dict = result._asdict() if hasattr(result, "_asdict") else {"retcode": getattr(result, "retcode", None)}
        ok_codes = {
            self.mt5.TRADE_RETCODE_DONE,
            self.mt5.TRADE_RETCODE_PLACED,
        }
        ok = int(result.retcode) in ok_codes
        reason = str(getattr(result, "comment", "")) or str(result_dict)
        return {
            "ok": ok,
            "reason": reason,
            "retcode": int(result.retcode),
            "order": int(getattr(result, "order", 0) or 0),
            "deal": int(getattr(result, "deal", 0) or 0),
            "price": price,
            "attempted": attempted,
            "raw": result_dict,
        }


def create_feed() -> MarketDataFeed:
    return MT5Feed()
