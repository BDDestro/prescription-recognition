// Drag-to-crop canvas for the Prescription Recognition app.
//
// Streamlit calls the default export again whenever the component's `data`
// changes (and on app reruns). `data` looks like:
//   { image: "data:image/jpeg;base64,...", box: {x1,y1,x2,y2} | null, max_height: 520 }
// Box coordinates are fractions of the image (0..1), measured from the top-left.
// When the user finishes a drag, the box is sent back to Python with
// setStateValue("box", {...}) which triggers a Streamlit rerun.

// Module-level cache: the module is imported once, so the decoded image can be
// reused across re-renders as long as the image data URL is unchanged.
let imageCache = { src: null, img: null };

function clamp01(value) {
  return Math.min(1, Math.max(0, value));
}

function round5(value) {
  return Math.round(value * 1e5) / 1e5;
}

function cleanBox(box) {
  if (!box || typeof box !== "object") return null;
  const x1 = Number(box.x1);
  const y1 = Number(box.y1);
  const x2 = Number(box.x2);
  const y2 = Number(box.y2);
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  const clean = {
    x1: clamp01(Math.min(x1, x2)),
    y1: clamp01(Math.min(y1, y2)),
    x2: clamp01(Math.max(x1, x2)),
    y2: clamp01(Math.max(y1, y2)),
  };
  return clean.x2 - clean.x1 > 0.002 && clean.y2 - clean.y1 > 0.002 ? clean : null;
}

function boxFromPoints(a, b) {
  return {
    x1: Math.min(a.x, b.x),
    y1: Math.min(a.y, b.y),
    x2: Math.max(a.x, b.x),
    y2: Math.max(a.y, b.y),
  };
}

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const root = parentElement.querySelector(".rx-crop");
  if (!root) return undefined;

  const canvas = root.querySelector("#rx-canvas");
  const stage = root.querySelector("#rx-stage");
  const empty = root.querySelector("#rx-empty");
  const readout = root.querySelector("#rx-readout");
  const clearBtn = root.querySelector("#rx-clear");
  const ctx = canvas.getContext("2d");

  const state = {
    img: null,
    box: cleanBox(data && data.box), // confirmed selection coming from Python
    start: null, // drag start point (normalised)
    current: null, // drag current point (normalised)
    loadToken: 0,
    disposed: false,
  };

  const emptyMessage = "Upload a prescription image to start cropping.";

  function updateReadout() {
    if (!state.img) {
      readout.textContent = "";
    } else if (state.start && state.current) {
      readout.textContent = "Release the mouse button to select this area.";
    } else if (state.box) {
      const b = state.box;
      readout.textContent =
        "Selected area: left " + Math.round(b.x1 * 100) + "%, top " + Math.round(b.y1 * 100) +
        "%, right " + Math.round(b.x2 * 100) + "%, bottom " + Math.round(b.y2 * 100) + "%.";
    } else {
      readout.textContent = "No area selected yet. Drag a rectangle around one medicine name.";
    }
    clearBtn.disabled = !state.img;
  }

  function draw() {
    if (!state.img) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;

    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(state.img, 0, 0, width, height);

    const dragging = state.start && state.current ? boxFromPoints(state.start, state.current) : null;
    const box = dragging || state.box;
    if (!box) return;

    const x = box.x1 * width;
    const y = box.y1 * height;
    const w = (box.x2 - box.x1) * width;
    const h = (box.y2 - box.y1) * height;

    // Dim everything outside the selected area a little.
    ctx.fillStyle = "rgba(15, 23, 42, 0.38)";
    ctx.fillRect(0, 0, width, y);
    ctx.fillRect(0, y + h, width, Math.max(0, height - y - h));
    ctx.fillRect(0, y, x, h);
    ctx.fillRect(x + w, y, Math.max(0, width - x - w), h);

    // Selection rectangle.
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = dragging ? "#ef4444" : "#0ea5e9";
    if (dragging) {
      ctx.setLineDash([7, 4]);
    } else {
      ctx.setLineDash([]);
    }
    ctx.strokeRect(x + 1, y + 1, Math.max(0, w - 2), Math.max(0, h - 2));
    ctx.setLineDash([]);

    // Small corner handles for a confirmed selection.
    if (!dragging) {
      const size = 8;
      ctx.fillStyle = "#0ea5e9";
      const corners = [
        [x, y],
        [x + w, y],
        [x, y + h],
        [x + w, y + h],
      ];
      for (const [cx, cy] of corners) {
        ctx.fillRect(cx - size / 2, cy - size / 2, size, size);
      }
    }
  }

  function fitCanvas() {
    if (!state.img) {
      canvas.style.display = "none";
      empty.style.display = "block";
      updateReadout();
      return;
    }
    empty.style.display = "none";
    canvas.style.display = "block";

    const availableWidth = Math.max(220, (stage.clientWidth || 640) - 22);
    const maxHeight = Math.max(160, Number(data && data.max_height) || 520);
    const naturalWidth = state.img.naturalWidth || 1;
    const naturalHeight = state.img.naturalHeight || 1;
    const scale = Math.min(availableWidth / naturalWidth, maxHeight / naturalHeight);
    const cssWidth = Math.max(1, Math.round(naturalWidth * scale));
    const cssHeight = Math.max(1, Math.round(naturalHeight * scale));
    const pixelRatio = window.devicePixelRatio || 1;

    canvas.style.width = cssWidth + "px";
    canvas.style.height = cssHeight + "px";
    canvas.width = Math.round(cssWidth * pixelRatio);
    canvas.height = Math.round(cssHeight * pixelRatio);
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

    updateReadout();
    draw();
  }

  function pointFromEvent(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: clamp01((event.clientX - rect.left) / Math.max(1, rect.width)),
      y: clamp01((event.clientY - rect.top) / Math.max(1, rect.height)),
    };
  }

  canvas.onpointerdown = (event) => {
    if (!state.img) return;
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch (err) {
      // Pointer capture is a nice-to-have; dragging inside the canvas still works.
    }
    state.start = pointFromEvent(event);
    state.current = state.start;
    updateReadout();
    draw();
  };

  canvas.onpointermove = (event) => {
    if (!state.start) return;
    state.current = pointFromEvent(event);
    draw();
  };

  function finishDrag(event) {
    if (!state.start) return;
    if (event && event.clientX !== undefined) {
      state.current = pointFromEvent(event);
    }
    const end = state.current || state.start;
    const box = boxFromPoints(state.start, end);
    state.start = null;
    state.current = null;
    try {
      if (event && canvas.hasPointerCapture && canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
    } catch (err) {
      // Ignore release problems.
    }

    // Ignore accidental clicks / tiny drags (smaller than ~1% of the image).
    if (box.x2 - box.x1 >= 0.008 && box.y2 - box.y1 >= 0.008) {
      state.box = box;
      setStateValue("box", {
        x1: round5(box.x1),
        y1: round5(box.y1),
        x2: round5(box.x2),
        y2: round5(box.y2),
        cleared: false,
        nonce: Date.now() + Math.random(),
      });
    }
    updateReadout();
    draw();
  }

  canvas.onpointerup = finishDrag;

  canvas.onpointercancel = () => {
    state.start = null;
    state.current = null;
    updateReadout();
    draw();
  };

  clearBtn.onclick = () => {
    state.box = null;
    state.start = null;
    state.current = null;
    updateReadout();
    draw();
    setStateValue("box", { cleared: true, nonce: Date.now() + Math.random() });
  };

  function loadImage() {
    const src = (data && data.image) || "";
    state.loadToken += 1;
    const token = state.loadToken;
    empty.textContent = emptyMessage;

    if (!src) {
      state.img = null;
      fitCanvas();
      return;
    }

    if (imageCache.src === src && imageCache.img && imageCache.img.complete) {
      state.img = imageCache.img;
      fitCanvas();
      return;
    }

    state.img = null;
    fitCanvas();
    const img = new Image();
    img.onload = () => {
      if (state.disposed || token !== state.loadToken) return;
      imageCache = { src, img };
      state.img = img;
      fitCanvas();
    };
    img.onerror = () => {
      if (state.disposed || token !== state.loadToken) return;
      state.img = null;
      empty.textContent = "The image could not be displayed. Try uploading it again.";
      fitCanvas();
      empty.style.display = "block";
    };
    img.src = src;
  }

  let resizeTimer = null;
  const onResize = () => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => {
      if (!state.disposed) fitCanvas();
    }, 80);
  };
  window.addEventListener("resize", onResize);

  loadImage();

  // Cleanup: React calls this before calling the default export again.
  return () => {
    state.disposed = true;
    state.loadToken += 1;
    window.removeEventListener("resize", onResize);
    window.clearTimeout(resizeTimer);
  };
}
