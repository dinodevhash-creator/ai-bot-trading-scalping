//+------------------------------------------------------------------+
//|                                            ScalpingAI_Bridge.mq5 |
//|     Hybrid ML Scalping EA Bridge for Exness & Headway MT5        |
//|     Connects MT5 terminal to Python FastAPI AI Bridge Server     |
//+------------------------------------------------------------------+
#property copyright "Scalping AI"
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

//--- Input Parameters
input string   InpServerUrl            = "http://127.0.0.1:8765";   // Python AI Bridge URL (add to MT5 WebRequest whitelist!)
input string   InpBearerToken          = "change_me_to_a_strong_random_token"; // Must match SCALPING_BRIDGE_TOKEN in .env
input string   InpBrokerProfile        = "exness_raw";              // exness_raw | exness_zero | exness_standard | headway_pro | headway_standard | headway_cent
input int      InpLookbackBars         = 200;                       // Closed candles sent to AI (>= 160)
input int      InpMaxSpreadPoints      = 25;                        // Local safety cap on spread in MT5 points (e.g. 25 pts = 2.5 pips on 5-digit/XAU)
input int      InpMaxSlippagePoints    = 15;                        // Max allowed slippage in points
input ulong    InpMagicNumber          = 20260501;                  // Unique EA Magic Number
input bool     InpEnableAutoTrailing   = true;                      // Enable Breakeven & Trailing Stop management
input bool     InpDryRunSignalOnly     = true;                      // TRUE = Log signals only (SAFE DEFAULT); FALSE = Execute real/demo orders
input int      InpHttpTimeoutMs        = 3000;                      // HTTP timeout (ms)

//--- Global State
CTrade   g_trade;
datetime g_lastBarTime       = 0;
int      g_beTriggerPoints   = 0;
int      g_trailDistPoints   = 0;

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   if(InpLookbackBars < 160)
   {
      Print("[ScalpingAI] ERROR: InpLookbackBars must be >= 160.");
      return(INIT_PARAMETERS_INCORRECT);
   }

   g_trade.SetExpertMagicNumber(InpMagicNumber);
   g_trade.SetDeviationInPoints(InpMaxSlippagePoints);
   ConfigureFillingMode();

   PrintFormat("[ScalpingAI] Initialized | Symbol=%s | TF=%s | Profile=%s | DryRun=%s",
               _Symbol, TimeframeToString(_Period), InpBrokerProfile,
               InpDryRunSignalOnly ? "TRUE (Log Only)" : "FALSE (Live Execution)");
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Configure MT5 order filling mode automatically (Exness/Headway)  |
//+------------------------------------------------------------------+
void ConfigureFillingMode()
{
   long filling = SymbolInfoInteger(_Symbol, SYMBOL_FILLING_MODE);
   if((filling & SYMBOL_FILLING_FOK) == SYMBOL_FILLING_FOK)
      g_trade.SetTypeFilling(ORDER_FILLING_FOK);
   else if((filling & SYMBOL_FILLING_IOC) == SYMBOL_FILLING_IOC)
      g_trade.SetTypeFilling(ORDER_FILLING_IOC);
   else
      g_trade.SetTypeFilling(ORDER_FILLING_RETURN);
}

//+------------------------------------------------------------------+
//| Convert ENUM_TIMEFRAMES to canonical string                      |
//+------------------------------------------------------------------+
string TimeframeToString(ENUM_TIMEFRAMES tf)
{
   switch(tf)
   {
      case PERIOD_M1:  return "M1";
      case PERIOD_M5:  return "M5";
      case PERIOD_M15: return "M15";
      default:         return "M5";
   }
}

//+------------------------------------------------------------------+
//| Count open positions by magic number                             |
//+------------------------------------------------------------------+
void CountOpenPositions(int &totalCount, int &symbolCount)
{
   totalCount  = 0;
   symbolCount = 0;
   int total   = PositionsTotal();
   for(int i = 0; i < total; i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber) continue;
      totalCount++;
      if(PositionGetString(POSITION_SYMBOL) == _Symbol)
         symbolCount++;
   }
}

//+------------------------------------------------------------------+
//| Normalize lot volume to Exness / Headway symbol step & bounds    |
//+------------------------------------------------------------------+
double NormalizeLotSize(double rawLots)
{
   double minLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(lotStep <= 0.0) lotStep = 0.01;

   double lots = MathFloor(rawLots / lotStep) * lotStep;
   if(lots < minLot) return 0.0;
   if(lots > maxLot) lots = maxLot;
   return NormalizeDouble(lots, 2);
}

//+------------------------------------------------------------------+
//| Lightweight JSON extractors (no external DLL required)           |
//+------------------------------------------------------------------+
string ExtractJsonString(const string json, const string key)
{
   string pattern = "\"" + key + "\":\"";
   int pos = StringFind(json, pattern);
   if(pos < 0) return "";
   int start = pos + StringLen(pattern);
   int end   = StringFind(json, "\"", start);
   if(end < 0) return "";
   return StringSubstr(json, start, end - start);
}

double ExtractJsonDouble(const string json, const string key)
{
   string pattern = "\"" + key + "\":";
   int pos = StringFind(json, pattern);
   if(pos < 0) return 0.0;
   int start = pos + StringLen(pattern);
   int end   = start;
   int len   = StringLen(json);
   while(end < len)
   {
      ushort ch = StringGetCharacter(json, end);
      if((ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == 'e' || ch == 'E' || ch == '+')
         end++;
      else
         break;
   }
   if(end <= start) return 0.0;
   return StringToDouble(StringSubstr(json, start, end - start));
}

//+------------------------------------------------------------------+
//| Serialize active positions for Python Correlation Guard          |
//+------------------------------------------------------------------+
string BuildOpenPositionsJson()
{
   string arr = "[";
   bool first = true;
   int total  = PositionsTotal();
   for(int i = 0; i < total; i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber) continue;

      string sym = PositionGetString(POSITION_SYMBOL);
      long   typ = PositionGetInteger(POSITION_TYPE);
      int    dir = (typ == POSITION_TYPE_BUY) ? 1 : -1;

      if(!first) arr += ",";
      arr += "{\"symbol\":\"" + sym + "\",\"direction\":" + IntegerToString(dir) + "}";
      first = false;
   }
   arr += "]";
   return arr;
}

//+------------------------------------------------------------------+
//| Build JSON payload for POST /predict                             |
//+------------------------------------------------------------------+
string BuildPredictPayload(double bid, double ask, int posTotal, int posSym)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, false); // Oldest -> Newest
   int copied = CopyRates(_Symbol, _Period, 1, InpLookbackBars, rates);
   if(copied < 160)
   {
      PrintFormat("[ScalpingAI] Not enough historical bars copied: %d", copied);
      return "";
   }

   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   int digits    = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   string json = "{";
   json += "\"broker_profile\":\"" + InpBrokerProfile + "\",";
   json += "\"broker_symbol\":\"" + _Symbol + "\",";
   json += "\"timeframe\":\"" + TimeframeToString(_Period) + "\",";
   json += "\"bid\":" + DoubleToString(bid, digits) + ",";
   json += "\"ask\":" + DoubleToString(ask, digits) + ",";
   json += "\"equity\":" + DoubleToString(equity, 2) + ",";
   json += "\"open_positions_total\":" + IntegerToString(posTotal) + ",";
   json += "\"open_positions_symbol\":" + IntegerToString(posSym) + ",";
   json += "\"open_positions\":" + BuildOpenPositionsJson() + ",";
   json += "\"candles\":[";

   for(int i = 0; i < copied; i++)
   {
      if(i > 0) json += ",";
      json += "{";
      json += "\"timestamp\":" + IntegerToString((long)rates[i].time) + ",";
      json += "\"open\":" + DoubleToString(rates[i].open, digits) + ",";
      json += "\"high\":" + DoubleToString(rates[i].high, digits) + ",";
      json += "\"low\":" + DoubleToString(rates[i].low, digits) + ",";
      json += "\"close\":" + DoubleToString(rates[i].close, digits) + ",";
      json += "\"volume\":" + IntegerToString((long)rates[i].tick_volume) + ",";
      json += "\"spread_points\":" + IntegerToString(rates[i].spread);
      json += "}";
   }
   json += "]}";
   return json;
}

//+------------------------------------------------------------------+
//| Manage open position Breakeven & ATR Trailing Stop               |
//+------------------------------------------------------------------+
void ManageOpenPositions()
{
   if(!InpEnableAutoTrailing || (g_beTriggerPoints <= 0 && g_trailDistPoints <= 0))
      return;

   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;

      long   type  = PositionGetInteger(POSITION_TYPE);
      double openP = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl    = PositionGetDouble(POSITION_SL);
      double tp    = PositionGetDouble(POSITION_TP);

      if(type == POSITION_TYPE_BUY)
      {
         double profitPts = (bid - openP) / point;
         double newSL = sl;
         if(g_beTriggerPoints > 0 && profitPts >= g_beTriggerPoints)
         {
            double beSL = NormalizeDouble(openP + MathMax(2, (int)(g_beTriggerPoints * 0.1)) * point, digits);
            if(beSL > newSL) newSL = beSL;
         }
         if(g_trailDistPoints > 0 && profitPts >= g_trailDistPoints * 1.4)
         {
            double trailSL = NormalizeDouble(bid - g_trailDistPoints * point, digits);
            if(trailSL > newSL && trailSL < bid) newSL = trailSL;
         }
         if(newSL > sl + point)
            g_trade.PositionModify(ticket, newSL, tp);
      }
      else if(type == POSITION_TYPE_SELL)
      {
         double profitPts = (openP - ask) / point;
         double newSL = sl;
         if(g_beTriggerPoints > 0 && profitPts >= g_beTriggerPoints)
         {
            double beSL = NormalizeDouble(openP - MathMax(2, (int)(g_beTriggerPoints * 0.1)) * point, digits);
            if(newSL == 0.0 || beSL < newSL) newSL = beSL;
         }
         if(g_trailDistPoints > 0 && profitPts >= g_trailDistPoints * 1.4)
         {
            double trailSL = NormalizeDouble(ask + g_trailDistPoints * point, digits);
            if((newSL == 0.0 || trailSL < newSL) && trailSL > ask) newSL = trailSL;
         }
         if(sl == 0.0 || newSL < sl - point)
            g_trade.PositionModify(ticket, newSL, tp);
      }
   }
}

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
   ManageOpenPositions();

   // Evaluate AI model strictly once per newly closed candle (prevents intrabar repainting)
   datetime curBarTime = iTime(_Symbol, _Period, 0);
   if(curBarTime == g_lastBarTime || curBarTime == 0)
      return;
   g_lastBarTime = curBarTime;

   int spreadPts = (int)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   if(spreadPts > InpMaxSpreadPoints)
   {
      PrintFormat("[ScalpingAI] Skip bar: live spread %d pts > max %d pts", spreadPts, InpMaxSpreadPoints);
      return;
   }

   int posTotal = 0, posSym = 0;
   CountOpenPositions(posTotal, posSym);

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   string payload = BuildPredictPayload(bid, ask, posTotal, posSym);
   if(payload == "") return;

   char   postData[];
   char   resultData[];
   string resultHeaders;
   StringToCharArray(payload, postData, 0, StringLen(payload), CP_UTF8);

   string headers = "Content-Type: application/json\r\nAuthorization: Bearer " + InpBearerToken + "\r\n";
   string url     = InpServerUrl + "/predict";

   ResetLastError();
   int httpCode = WebRequest("POST", url, headers, InpHttpTimeoutMs, postData, resultData, resultHeaders);
   if(httpCode != 200)
   {
      PrintFormat("[ScalpingAI] Bridge HTTP error: code=%d lastErr=%d (Ensure %s is in Tools->Options->Expert Advisors->Allow WebRequest)",
                  httpCode, GetLastError(), InpServerUrl);
      return;
   }

   string resp   = CharArrayToString(resultData, 0, WHOLE_ARRAY, CP_UTF8);
   string action = ExtractJsonString(resp, "action");
   string reason = ExtractJsonString(resp, "reason");
   string regime = ExtractJsonString(resp, "regime");
   double conf   = ExtractJsonDouble(resp, "confidence");
   double lots   = NormalizeLotSize(ExtractJsonDouble(resp, "lot_size"));
   double slPx   = ExtractJsonDouble(resp, "sl_price");
   double tpPx   = ExtractJsonDouble(resp, "tp_price");
   g_beTriggerPoints = (int)ExtractJsonDouble(resp, "breakeven_trigger_points");
   g_trailDistPoints = (int)ExtractJsonDouble(resp, "trailing_distance_points");

   PrintFormat("[ScalpingAI] Signal=%s | Conf=%.3f | Regime=%s | Lots=%.2f | SL=%.5f | TP=%.5f | Reason=%s",
               action, conf, regime, lots, slPx, tpPx, reason);

   if(action == "HOLD" || lots <= 0.0 || InpDryRunSignalOnly)
      return;

   // Re-verify spread right before order dispatch
   if((int)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD) > InpMaxSpreadPoints)
   {
      Print("[ScalpingAI] Aborted execution: spread widened during inference.");
      return;
   }

   bool ok = false;
   string comment = StringFormat("ScalpAI_%s_%.2f", InpBrokerProfile, conf);
   if(action == "BUY")
      ok = g_trade.Buy(lots, _Symbol, 0.0, slPx, tpPx, comment);
   else if(action == "SELL")
      ok = g_trade.Sell(lots, _Symbol, 0.0, slPx, tpPx, comment);

   if(!ok)
      PrintFormat("[ScalpingAI] OrderSend failed | retcode=%d | desc=%s",
                  g_trade.ResultRetcode(), g_trade.ResultRetcodeDescription());
}

//+------------------------------------------------------------------+
//| Sync closed trade outcomes back to Python RiskManager            |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
{
   if(trans.type != TRADE_TRANSACTION_DEAL_ADD) return;
   if(!HistoryDealSelect(trans.deal)) return;
   if(HistoryDealGetInteger(trans.deal, DEAL_MAGIC) != (long)InpMagicNumber) return;

   long entryType = HistoryDealGetInteger(trans.deal, DEAL_ENTRY);
   if(entryType != DEAL_ENTRY_OUT && entryType != DEAL_ENTRY_OUT_BY) return;

   double netPnl = HistoryDealGetDouble(trans.deal, DEAL_PROFIT)
                 + HistoryDealGetDouble(trans.deal, DEAL_COMMISSION)
                 + HistoryDealGetDouble(trans.deal, DEAL_SWAP);

   string payload = "{";
   payload += "\"broker_profile\":\"" + InpBrokerProfile + "\",";
   payload += "\"broker_symbol\":\"" + _Symbol + "\",";
   payload += "\"net_pnl\":" + DoubleToString(netPnl, 4) + ",";
   payload += "\"exit_reason\":\"MT5_DEAL_OUT\"}";

   char   postData[];
   char   resultData[];
   string resultHeaders;
   StringToCharArray(payload, postData, 0, StringLen(payload), CP_UTF8);
   string headers = "Content-Type: application/json\r\nAuthorization: Bearer " + InpBearerToken + "\r\n";
   WebRequest("POST", InpServerUrl + "/trade/report", headers, 2000, postData, resultData, resultHeaders);
}
//+------------------------------------------------------------------+
