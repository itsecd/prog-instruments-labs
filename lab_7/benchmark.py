import qrcode

for i in range(50):
    qr = qrcode.QRCode(border=0)
    qr.add_data(f"{i:03d}-" + "abc0123456789" * 80)
    qr.get_matrix()