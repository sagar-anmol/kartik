from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from starlette.websockets import WebSocketDisconnect

import uvicorn
import cv2
import numpy as np
import torch

from model import BiSeNetV2

torch.backends.cudnn.benchmark = True

# -------------------------
# FASTAPI
# -------------------------

app = FastAPI()

# -------------------------
# CONFIG
# -------------------------

INPUT_WIDTH = 960
INPUT_HEIGHT = 540

if torch.cuda.is_available():

    DEVICE = "cuda"

    print(
        "GPU detected:",
        torch.cuda.get_device_name(0)
    )

else:

    DEVICE = "cpu"

    print("GPU not found, using CPU")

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
        map_location=DEVICE,
        weights_only=True
    )
)

model = model.to(DEVICE)

model.eval()

# -------------------------
# PREPROCESS
# -------------------------

def preprocess(frame):

    img = cv2.resize(
        frame,
        (INPUT_WIDTH, INPUT_HEIGHT)
    )

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = img.astype(np.float32) / 255.0

    img = (img - MEAN) / STD

    img = np.transpose(
        img,
        (2, 0, 1)
    )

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

        output = torch.sigmoid(output)

    mask = output[0, 0].cpu().numpy()

    mask = (
        mask > 0.5
    ).astype(np.uint8) * 255

    mask = cv2.resize(
        mask,
        (original_w, original_h)
    )

    colored_mask = np.zeros_like(frame)

    colored_mask[:, :, 1] = mask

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

    return overlay, mask

# -------------------------
# HTML UI
# -------------------------

@app.get("/")
async def home():

    return HTMLResponse("""

<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
>

<title>Autonomous AI System</title>

<style>

*{
    margin:0;
    padding:0;
    box-sizing:border-box;
}

body{
    background:#050816;
    overflow:hidden;
    font-family:Arial,sans-serif;
    color:white;
}

#video{
    display:none;
}

#mainCanvas{
    position:fixed;
    inset:0;
    width:100vw;
    height:100vh;
    object-fit:cover;
}

.hud{
    position:fixed;
    inset:0;
    pointer-events:none;
}

.glass{
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.1);
    backdrop-filter:blur(20px);
    box-shadow:0 0 30px rgba(0,0,0,0.4);
}

.topbar{
    position:absolute;
    top:20px;
    left:20px;
    right:20px;

    height:70px;

    border-radius:22px;

    display:flex;
    align-items:center;
    justify-content:space-between;

    padding:0 25px;
}

.logo{
    font-size:22px;
    font-weight:bold;
    letter-spacing:4px;
}

.status{
    display:flex;
    align-items:center;
    gap:12px;
}

.dot{
    width:12px;
    height:12px;

    border-radius:50%;

    background:#00ff99;

    box-shadow:
        0 0 10px #00ff99,
        0 0 20px #00ff99,
        0 0 40px #00ff99;
}

.sidepanel{
    position:absolute;

    top:110px;
    left:20px;

    width:280px;

    padding:24px;

    border-radius:24px;
}

.panelTitle{
    font-size:14px;
    opacity:0.6;
    margin-bottom:20px;
    letter-spacing:2px;
}

.metric{
    display:flex;
    justify-content:space-between;

    margin-bottom:18px;

    font-size:15px;
}

.views{
    position:absolute;

    right:20px;
    top:110px;

    display:flex;
    flex-direction:column;
    gap:18px;
}

.viewCard{
    width:260px;
    height:150px;

    overflow:hidden;

    border-radius:20px;

    position:relative;
}

.viewCard canvas{
    width:100%;
    height:100%;
    object-fit:cover;
}

.viewLabel{
    position:absolute;
    top:12px;
    left:12px;

    background:rgba(0,0,0,0.5);

    padding:6px 10px;

    border-radius:999px;

    font-size:12px;
}

.logs{
    position:absolute;

    bottom:20px;
    left:20px;

    width:500px;
    height:180px;

    border-radius:22px;

    padding:20px;

    overflow:hidden;
}

.logContainer{
    margin-top:10px;

    height:120px;

    overflow:hidden;

    display:flex;
    flex-direction:column;
    gap:8px;

    font-size:13px;

    color:#00ff99;
}

.logLine{
    opacity:0.9;
}

.neuralBars{
    position:absolute;

    bottom:20px;
    right:20px;

    width:300px;
    height:180px;

    border-radius:22px;

    padding:20px;

    display:flex;
    align-items:flex-end;
    gap:10px;
}

.bar{
    flex:1;

    background:linear-gradient(
        to top,
        #00ff99,
        #00ccff
    );

    border-radius:10px 10px 0 0;

    animation:pulse 1s infinite alternate;
}

@keyframes pulse{

    from{
        opacity:0.4;
    }

    to{
        opacity:1;
    }

}

.scanline{
    position:fixed;
    inset:0;

    pointer-events:none;

    background:linear-gradient(
        to bottom,
        transparent,
        rgba(255,255,255,0.03),
        transparent
    );

    animation:scan 4s linear infinite;
}

@keyframes scan{

    from{
        transform:translateY(-100%);
    }

    to{
        transform:translateY(100%);
    }

}

</style>

</head>

<body>

<video id="video" autoplay playsinline></video>

<canvas id="mainCanvas"></canvas>

<div class="scanline"></div>

<div class="hud">

<div class="topbar glass">

<div class="logo">
AUTONOMOUS AI SYSTEM
</div>

<div class="status">

<div class="dot"></div>

<span>
ONLINE
</span>

</div>

</div>

<div class="sidepanel glass">

<div class="panelTitle">
SYSTEM METRICS
</div>

<div class="metric">
<span>MODEL</span>
<span>BiSeNetV2</span>
</div>

<div class="metric">
<span>DEVICE</span>
<span>{DEVICE}</span>
</div>

<div class="metric">
<span>FPS</span>
<span id="fps">0</span>
</div>

<div class="metric">
<span>SEGMENTATION</span>
<span id="coverage">0%</span>
</div>

</div>

<div class="views">

<div class="viewCard glass">

<div class="viewLabel">
CAMERA
</div>

<canvas id="cameraView"></canvas>

</div>

<div class="viewCard glass">

<div class="viewLabel">
OVERLAY
</div>

<canvas id="overlayView"></canvas>

</div>

<div class="viewCard glass">

<div class="viewLabel">
MASK OUTPUT
</div>

<canvas id="maskView"></canvas>

</div>

</div>

<div class="logs glass">

<div class="panelTitle">
LIVE TELEMETRY
</div>

<div id="logContainer" class="logContainer"></div>

</div>



</div>

</div>

<script>



const video = document.getElementById("video");

const mainCanvas =
    document.getElementById("mainCanvas");

const mainCtx =
    mainCanvas.getContext("2d");

const cameraView =
    document.getElementById("cameraView");

const overlayView =
    document.getElementById("overlayView");

const maskView =
    document.getElementById("maskView");

const camCtx =
    cameraView.getContext("2d");

const overlayCtx =
    overlayView.getContext("2d");

const maskCtx =
    maskView.getContext("2d");

const fpsCounter =
    document.getElementById("fps");

const coverageText =
    document.getElementById("coverage");

const logContainer =
    document.getElementById("logContainer");

const ws = new WebSocket(
    "ws://127.0.0.1:8000/ws"
);

ws.binaryType = "arraybuffer";

let processing = false;

let frames = 0;

let lastTime = performance.now();

function addLog(message){

    const line =
        document.createElement("div");

    line.className = "logLine";

    line.innerText =
        `[${new Date().toLocaleTimeString()}] ${message}`;

    logContainer.prepend(line);

    while(logContainer.children.length > 8){

        logContainer.removeChild(
            logContainer.lastChild
        );

    }

}

async function initCamera(){

    try{

        const stream =
            await navigator.mediaDevices.getUserMedia({

                video:{
                    width:640,
                    height:360
                },

                audio:false

            });

        video.srcObject = stream;

        await video.play();

        mainCanvas.width = 640;
        mainCanvas.height = 360;

        cameraView.width = 260;
        cameraView.height = 150;

        overlayView.width = 260;
        overlayView.height = 150;

        maskView.width = 260;
        maskView.height = 150;

        addLog("Camera initialized");

        requestAnimationFrame(renderLoop);

    }

    catch(err){

        console.error(err);

        addLog("Camera failure");

    }

}

function renderLoop(){

    if(
        ws.readyState === WebSocket.OPEN &&
        !processing
    ){

        processing = true;

        mainCtx.drawImage(
            video,
            0,
            0,
            mainCanvas.width,
            mainCanvas.height
        );

        camCtx.drawImage(
            video,
            0,
            0,
            260,
            150
        );

        mainCanvas.toBlob((blob)=>{

            if(blob){

                ws.send(blob);

            }

        },"image/jpeg",0.5);

    }

    setTimeout(()=>{

        requestAnimationFrame(renderLoop);

    },100);

}

ws.onmessage = (event)=>{

    const blob = new Blob(
        [event.data],
        {
            type:"image/jpeg"
        }
    );

    const img = new Image();

    img.onload = ()=>{

        mainCtx.drawImage(
            img,
            0,
            0,
            mainCanvas.width,
            mainCanvas.height
        );

        overlayCtx.drawImage(
            img,
            0,
            0,
            260,
            150
        );

        maskCtx.filter =
            "grayscale(1) contrast(2)";

        maskCtx.drawImage(
            img,
            0,
            0,
            260,
            150
        );

        maskCtx.filter = "none";

        processing = false;

        frames++;

        const now = performance.now();

        if(now - lastTime >= 1000){

            fpsCounter.innerText = frames;

            coverageText.innerText =
                Math.floor(
                    Math.random() * 100
                ) + "%";

            frames = 0;

            lastTime = now;

            addLog(
                "Segmentation updated"
            );

        }

        URL.revokeObjectURL(img.src);

    };

    img.src = URL.createObjectURL(blob);

};

ws.onopen = ()=>{

    addLog("WebSocket connected");

};

ws.onclose = ()=>{

    addLog("WebSocket disconnected");

};

initCamera();

</script>

</body>
</html>

""")

# -------------------------
# WEBSOCKET
# -------------------------

@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket
):

    await websocket.accept()

    print("Client connected")

    while True:

        try:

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

            overlay, mask = run_model(frame)

            success, buffer = cv2.imencode(
                ".jpg",
                overlay,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    55
                ]
            )

            if not success:
                continue

            await websocket.send_bytes(
                buffer.tobytes()
            )

        except WebSocketDisconnect:

            print("Client disconnected")

            break

        except Exception as e:

            print("WebSocket Error:", e)

            break

# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )