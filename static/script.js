function populate() {
    let ragaSel = document.getElementById("raga");
    let start = document.getElementById("start");
    let end = document.getElementById("end");

    for (let r in RAGAS) ragaSel.innerHTML += `<option>${r}</option>`;
    for (let s in SWARAS) {
        start.innerHTML += `<option>${s}</option>`;
        end.innerHTML += `<option>${s}</option>`;
    }
}

function animate(t, p) {
    const canvas = document.getElementById("animCanvas");
    const ctx = canvas.getContext("2d");

    canvas.width = 800;
    canvas.height = 200;

    let i = 0;

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        ctx.beginPath();
        ctx.moveTo(0, canvas.height - p[0]/6);

        for (let j = 1; j < i; j++) {
            ctx.lineTo(j*2, canvas.height - p[j]/6);
        }

        ctx.strokeStyle = "#c5a880";
        ctx.lineWidth = 2;
        ctx.stroke();

        i++;
        if (i < p.length) requestAnimationFrame(draw);
    }

    draw();
}

function compute() {
    fetch('/compute', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
            start: document.getElementById("start").value,
            end: document.getElementById("end").value,
            T: document.getElementById("T").value,
            gamma: document.getElementById("gamma").value,
            raga: document.getElementById("raga").value
        })
    })
    .then(res => res.json())
    .then(data => {

        document.getElementById("traj").src = "data:image/png;base64," + data.trajectory;
        document.getElementById("phase").src = "data:image/png;base64," + data.phase;
        document.getElementById("spec").src = "data:image/png;base64," + data.spectrogram;
        document.getElementById("audio").src = "data:audio/wav;base64," + data.audio;

        animate(data.t, data.p);
    });
}

populate();