"""マルチペア asyncio TCPサーバー。

各ペアごとにポートをオフセットして待ち受け、
MQL5 EAからのリクエストを処理してMLシグナルを返す。
"""

import asyncio
import json
import logging
import struct
from pathlib import Path

from python.config_loader import load_pair_config, get_configured_pairs
from python.server.pair_handler import PairHandler
from python.server.portfolio_coordinator import PortfolioCoordinator

logger = logging.getLogger(__name__)


class MultiPairServer:
    """マルチペア asyncioサーバー。"""

    def __init__(
        self,
        pairs: list[str] | None = None,
        host: str = "127.0.0.1",
        base_port: int = 5555,
    ):
        self.pairs = pairs or get_configured_pairs()
        self.host = host
        self.base_port = base_port

        self.handlers: dict[str, PairHandler] = {}
        self.coordinator = PortfolioCoordinator()
        self.servers: list[asyncio.Server] = []

    async def start(self):
        """全ペアのサーバーを起動。"""
        logger.info(f"Starting multi-pair server: {self.pairs}")

        for i, symbol in enumerate(self.pairs):
            port = self.base_port + i
            config = load_pair_config(symbol)
            handler = PairHandler(symbol, config, self.coordinator)
            self.handlers[symbol] = handler

            server = await asyncio.start_server(
                lambda r, w, h=handler: self._handle_connection(r, w, h),
                self.host,
                port,
            )
            self.servers.append(server)
            logger.info(f"  {symbol}: listening on {self.host}:{port}")

        logger.info("All servers started. Press Ctrl+C to stop.")

        # 全サーバーを並行実行
        await asyncio.gather(
            *(server.serve_forever() for server in self.servers)
        )

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        handler: PairHandler,
    ):
        """TCP接続を処理。length-prefixed JSON。"""
        addr = writer.get_extra_info("peername")
        logger.info(f"{handler.symbol}: connection from {addr}")

        try:
            while True:
                # 4バイトのメッセージ長を読む
                length_bytes = await reader.readexactly(4)
                msg_len = struct.unpack(">I", length_bytes)[0]

                if msg_len > 1_000_000:
                    logger.error(f"{handler.symbol}: message too large ({msg_len} bytes)")
                    break

                # メッセージ本体を読む
                data = await reader.readexactly(msg_len)
                request = json.loads(data.decode("utf-8"))

                # ハンドラで処理
                response = handler.process_request(request)

                # レスポンス送信
                resp_bytes = json.dumps(response).encode("utf-8")
                writer.write(struct.pack(">I", len(resp_bytes)))
                writer.write(resp_bytes)
                await writer.drain()

        except asyncio.IncompleteReadError:
            logger.info(f"{handler.symbol}: connection closed by client")
        except Exception as e:
            logger.error(f"{handler.symbol}: error: {e}")
        finally:
            writer.close()
            await writer.wait_closed()

    async def stop(self):
        """全サーバーを停止。"""
        for server in self.servers:
            server.close()
        for server in self.servers:
            await server.wait_closed()
        logger.info("All servers stopped.")


async def main():
    """メインエントリーポイント。"""
    import argparse

    parser = argparse.ArgumentParser(description="FX MultiStyle Server")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    server = MultiPairServer(pairs=args.pairs, host=args.host, base_port=args.port)
    try:
        await server.start()
    except KeyboardInterrupt:
        await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
