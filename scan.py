import asyncio
from bleak import BleakScanner

async def run():
    print("micro:bitを探しています...（10秒間スキャン）")
    # タイムアウトを10秒に延ばし、名前で判定
    devices = await BleakScanner.discover(timeout=10.0)
    
    found = False
    for d in devices:
        # 名前が存在し、かつ "micro:bit" という文字が含まれているか確認
        if d.name and "micro:bit" in d.name:
            print(f"✅ 発見しました！")
            print(f"名前: {d.name}")
            print(f"アドレス: {d.address}")
            found = True
            break
            
    if not found:
        print("❌ 見つかりませんでした。")
        print("【確認】micro:bitのLEDにアイコンは出ていますか？")

asyncio.run(run())