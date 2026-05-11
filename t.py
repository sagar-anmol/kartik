from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from starlette.websockets import WebSocketDisconnect

import uvicorn
import cv2
import numpy as np
import torch

from model import BiSeNetV2

# -------------------------
# FASTAPI
# -------------------------

app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

# -------------------------
# CONFIG
# -------------------------

INPUT_WIDTH = 960
INPUT_HEIGHT = 540

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

# -------------------------
# LOAD MODEL
# -------------------------

model = BiSeNetV2(
    n_classes=1,
    output_aux=False
)

model.head.conv_out = torch.nn.Conv2d(
    1024,
    1,
    kernel_size=1
)

model.load_state_dict(
    torch.load(
        "best.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

print(f"Using device: {DEVICE}")

# -------------------------
# PREPROCESS
# -------------------------

def preprocess(frame):

    img = cv2.resize(
        frame,
        (INPUT_WIDTH, INPUT_HEIGHT)
    )

    # BGR -> RGB
    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # normalize
    img = img.astype(np.float32) / 255.0

    img = (img - MEAN) / STD

    # HWC -> CHW
    img = np.transpose(
        img,
        (2, 0, 1)
    )

    # tensor
    img = torch.tensor(
        img
    ).float().unsqueeze(0)

    img = img.to(DEVICE)

    return img

# -------------------------
# INFERENCE
# -------------------------

def run_model(frame):

    original_h, original_w = frame.shape[:2]

    input_tensor = preprocess(frame)

    with torch.no_grad():

        output = model(input_tensor)

        # sigmoid
        output = torch.sigmoid(output)

    mask = output[0, 0].cpu().numpy()

    # threshold
    mask = (
        mask > 0.5
    ).astype(np.uint8) * 255

    # resize back
    mask = cv2.resize(
        mask,
        (original_w, original_h)
    )

    # -------------------------
    # TESLA STYLE OVERLAY
    # -------------------------

    colored_mask = np.zeros_like(frame)

    # neon green
    colored_mask[:, :, 1] = mask

    # glow
    glow = cv2.GaussianBlur(
        colored_mask,
        (0, 0),
        12
    )

    overlay = cv2.addWeighted(
        frame,
        1.0,
        glow,
        0.8,
        0
    )

    return overlay

# -------------------------
# ROUTES
# -------------------------

@app.get("/")
async def home():

    with open(
        "templates/index.html",
        "r",
        encoding="utf-8"
    ) as f:

        return HTMLResponse(
            f.read()
        )

# -------------------------
# WEBSOCKET
# -------------------------

@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket
):

    await websocket.accept()

    print("Client connected")

    try:

        while True:

            # receive frame
            data = await websocket.receive_bytes()

            nparr = np.frombuffer(
                data,
                np.uint8
            )

            frame = cv2.imdecode(
                nparr,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                continue

            # inference
            overlay = run_model(frame)

            # jpeg compress
            success, buffer = cv2.imencode(
                ".jpg",
                overlay,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    60
                ]
            )

            if not success:
                continue

            # send back
            await websocket.send_bytes(
                buffer.tobytes()
            )

    except WebSocketDisconnect:

        print("Client disconnected")

    except Exception as e:

        print("WebSocket Error:", e)

# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )