"""Send fake Lambda Function URL events to a Lambda container running locally.

    docker run --rm -p 9000:8080 pv-defect-lambda:latest      # in one terminal
    python test_lambda_local.py                               # in another
Needs the dataset: bash download_data.sh
"""
import base64, json, sys, uuid
import requests

RIE = "http://localhost:9000/2015-03-31/functions/function/invocations"   # Lambda Runtime Interface Emulator
IMG = "elpv-dataset/src/elpv_dataset/data/images/cell0001.png"


def event(method, path, body=b"", content_type=None):
    headers = {"host": "example.lambda-url.us-east-1.on.aws"}
    if content_type:
        headers["content-type"] = content_type
    return {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": headers, "isBase64Encoded": True, "body": base64.b64encode(body).decode(),
        "requestContext": {
            "accountId": "anonymous", "apiId": "example", "domainName": headers["host"],
            "domainPrefix": "example", "requestId": str(uuid.uuid4()), "routeKey": "$default",
            "stage": "$default", "time": "01/Jan/2027:00:00:00 +0000", "timeEpoch": 0,
            "http": {"method": method, "path": path, "protocol": "HTTP/1.1",
                     "sourceIp": "127.0.0.1", "userAgent": "test"},
        },
    }


def multipart(filename, data):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: image/png\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def events():
    body, ctype = multipart("cell0001.png", open(IMG, "rb").read())
    return {"GET /health": event("GET", "/health"),
            "POST /predict": event("POST", "/predict", body, ctype),
            "POST /predict (not an image)": event("POST", "/predict", *multipart("x.txt", b"hello"))}


if __name__ == "__main__":
    for name, ev in events().items():
        out = requests.post(sys.argv[1] if len(sys.argv) > 1 else RIE, json=ev, timeout=120).json()
        print(name, "->", out.get("statusCode"), out.get("body"))
