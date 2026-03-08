//+------------------------------------------------------------------+
//| JsonParser.mqh - 簡易JSONパーサー/ビルダー                         |
//+------------------------------------------------------------------+
#ifndef JSON_PARSER_MQH
#define JSON_PARSER_MQH

class CJsonBuilder
{
private:
   string m_json;
   bool   m_first;

public:
   CJsonBuilder() { Clear(); }

   void Clear()
   {
      m_json = "{";
      m_first = true;
   }

   void AddString(string key, string value)
   {
      if(!m_first) m_json += ",";
      m_json += "\"" + key + "\":\"" + value + "\"";
      m_first = false;
   }

   void AddDouble(string key, double value)
   {
      if(!m_first) m_json += ",";
      m_json += "\"" + key + "\":" + DoubleToString(value, 6);
      m_first = false;
   }

   void AddInt(string key, int value)
   {
      if(!m_first) m_json += ",";
      m_json += "\"" + key + "\":" + IntegerToString(value);
      m_first = false;
   }

   void AddLong(string key, long value)
   {
      if(!m_first) m_json += ",";
      m_json += "\"" + key + "\":" + IntegerToString(value);
      m_first = false;
   }

   void AddRawJson(string key, string raw)
   {
      if(!m_first) m_json += ",";
      m_json += "\"" + key + "\":" + raw;
      m_first = false;
   }

   string Build()
   {
      return m_json + "}";
   }
};


class CJsonParser
{
public:
   static string GetStringValue(string json, string key)
   {
      string search = "\"" + key + "\":\"";
      int pos = StringFind(json, search);
      if(pos < 0) return "";
      pos += StringLen(search);
      int end = StringFind(json, "\"", pos);
      if(end < 0) return "";
      return StringSubstr(json, pos, end - pos);
   }

   static double GetDoubleValue(string json, string key)
   {
      string search = "\"" + key + "\":";
      int pos = StringFind(json, search);
      if(pos < 0) return 0.0;
      pos += StringLen(search);

      // Skip whitespace
      while(pos < StringLen(json) && StringGetCharacter(json, pos) == ' ')
         pos++;

      int end = pos;
      while(end < StringLen(json))
      {
         ushort ch = StringGetCharacter(json, end);
         if(ch == ',' || ch == '}' || ch == ']') break;
         end++;
      }
      return StringToDouble(StringSubstr(json, pos, end - pos));
   }

   static int GetIntValue(string json, string key)
   {
      return (int)GetDoubleValue(json, key);
   }

   static string GetArrayElement(string json, string array_key, int index)
   {
      string search = "\"" + array_key + "\":[";
      int pos = StringFind(json, search);
      if(pos < 0) return "";
      pos += StringLen(search);

      int depth = 0;
      int elem_start = pos;
      int elem_count = 0;

      for(int i = pos; i < StringLen(json); i++)
      {
         ushort ch = StringGetCharacter(json, i);
         if(ch == '{') depth++;
         if(ch == '}') depth--;
         if(ch == ']' && depth == 0) break;
         if(ch == ',' && depth == 0)
         {
            if(elem_count == index)
               return StringSubstr(json, elem_start, i - elem_start);
            elem_count++;
            elem_start = i + 1;
         }
      }

      if(elem_count == index)
      {
         int end = StringFind(json, "]", elem_start);
         if(end > elem_start)
            return StringSubstr(json, elem_start, end - elem_start);
      }
      return "";
   }
};

#endif
