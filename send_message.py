import asyncio
import msvcrt
from bleak import BleakClient

# 特定したアドレス
ADDRESS = "E5:FB:40:56:36:0C"

# 調査結果に基づいた書き込み用UUID
UART_RX_CHAR_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

async def main():
    print(f"{ADDRESS} に接続してメッセージを送ります...")
    
    try:
        async with BleakClient(ADDRESS) as client:
            if client.is_connected:
                print("✅ 接続成功！")
                print("キーを押すと即座に送信されます（終了するには Ctrl+C）")
                
                while True:
                    # キーボードから1文字読み取る（ブロッキング）
                    if msvcrt.kbhit():
                        char = msvcrt.getch().decode('utf-8')
                        
                        # 文字を表示
                        print(char, end='', flush=True)
                        
                        # 改行コードを付与して送信
                        message_to_send = char + "\n"
                        
                        # データをバイト形式で送信
                        await client.write_gatt_char(UART_RX_CHAR_UUID, message_to_send.encode('utf-8'))
                        
                    # 短いスリープでCPU負荷を軽減
                    await asyncio.sleep(0.01)
            else:
                print("❌ 接続できませんでした。")
    except KeyboardInterrupt:
        print("\n終了します。")
    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    asyncio.run(main())