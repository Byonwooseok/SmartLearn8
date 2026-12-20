"""Kiểm tra nạp mô hình, giao diện và dự đoán trên ảnh mẫu."""
from backend import studio8 as app
from ml import experiment, control, features, size_study
from PIL import Image
from threading import Thread
from urllib.request import urlopen

def main():
    app.boot()
    app.state['busy'] = False
    assert app.state['active'] == 'M8_cam'
    with app.ThreadingHTTPServer(('127.0.0.1', 0), app.API) as server:
        server.addr = f'127.0.0.1:{server.server_port}'
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urlopen('http://' + server.addr + '/') as response:
                assert b'SmartLearn' in response.read()
        finally:
            server.shutdown()
    paths = app.rows(app.ROOT/'results/internet8/split.csv')
    item = next(r for r in paths if r['role']=='known')
    with Image.open(app.ROOT/item['path']) as image:
        for version in app.status()['models']:
            app.activate(version)
            result = app.classify(image)
            assert len(result['scores']) == 8
            if version.startswith('M8_net'):
                ref = app.rows(app.VERS/version/'predictions.csv')
                assert len(ref)==250 and ref[0]['path']==item['path']
                assert ref[0]['decision']==result['decision']
            print(version, result['decision'])
    print('OK')

if __name__ == '__main__':
    main()
