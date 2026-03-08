//+------------------------------------------------------------------+
//| SocketClient.mqh - Python通信用ソケットクライアント                 |
//+------------------------------------------------------------------+
#ifndef SOCKET_CLIENT_MQH
#define SOCKET_CLIENT_MQH

class CSocketClient
{
private:
   int      m_socket;
   string   m_host;
   int      m_port;
   int      m_timeout_ms;
   bool     m_connected;

public:
   CSocketClient()
   {
      m_socket = INVALID_HANDLE;
      m_host = "127.0.0.1";
      m_port = 5555;
      m_timeout_ms = 50;
      m_connected = false;
   }

   ~CSocketClient()
   {
      Disconnect();
   }

   void SetParams(string host, int port, int timeout_ms)
   {
      m_host = host;
      m_port = port;
      m_timeout_ms = timeout_ms;
   }

   bool Connect()
   {
      if(m_connected) return true;

      m_socket = SocketCreate();
      if(m_socket == INVALID_HANDLE)
      {
         Print("SocketClient: Failed to create socket. Error: ", GetLastError());
         return false;
      }

      if(!SocketConnect(m_socket, m_host, m_port, m_timeout_ms))
      {
         Print("SocketClient: Failed to connect to ", m_host, ":", m_port);
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
         return false;
      }

      m_connected = true;
      Print("SocketClient: Connected to ", m_host, ":", m_port);
      return true;
   }

   void Disconnect()
   {
      if(m_socket != INVALID_HANDLE)
      {
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
      }
      m_connected = false;
   }

   bool IsConnected() { return m_connected; }

   bool Send(string message)
   {
      if(!m_connected) return false;

      uchar data[];
      int len = StringToCharArray(message, data, 0, WHOLE_ARRAY, CP_UTF8);
      if(len <= 0) return false;

      // Length prefix (4 bytes, big-endian)
      uchar header[4];
      header[0] = (uchar)((len >> 24) & 0xFF);
      header[1] = (uchar)((len >> 16) & 0xFF);
      header[2] = (uchar)((len >> 8) & 0xFF);
      header[3] = (uchar)(len & 0xFF);

      if(SocketSend(m_socket, header, 4) != 4) { Reconnect(); return false; }
      if(SocketSend(m_socket, data, len) != len) { Reconnect(); return false; }

      return true;
   }

   string Receive()
   {
      if(!m_connected) return "";

      // Read length prefix
      uchar header[];
      ArrayResize(header, 4);
      int read = SocketRead(m_socket, header, 4, m_timeout_ms);
      if(read != 4) return "";

      int msg_len = (header[0] << 24) | (header[1] << 16) | (header[2] << 8) | header[3];
      if(msg_len <= 0 || msg_len > 1048576) return "";  // max 1MB

      uchar data[];
      ArrayResize(data, msg_len);
      read = SocketRead(m_socket, data, msg_len, m_timeout_ms);
      if(read != msg_len) return "";

      return CharArrayToString(data, 0, read, CP_UTF8);
   }

   string SendAndReceive(string message)
   {
      if(!Send(message)) return "";
      return Receive();
   }

private:
   void Reconnect()
   {
      Disconnect();
      Sleep(100);
      Connect();
   }
};

#endif
