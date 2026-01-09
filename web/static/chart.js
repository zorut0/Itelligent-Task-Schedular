function drawChart(ctx, data) {
    let max = Math.max(...data);
    let html = "";
    for (let v of data) {
        let h = (v / max) * 100;
        html += `<div style="height:${h}px;width:20px;background:#3498db;margin:2px;display:inline-block"></div>`;
    }
    ctx.innerHTML = html;
}
