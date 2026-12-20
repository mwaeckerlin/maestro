"""The SYSTEM panel of the sidebar on a GPU whose memory NVML refuses.

NVML of the NVIDIA GB10, whose GPU uses the memory of the system, refuses
nvmlDeviceGetMemoryInfo with NVMLError_NotSupported while the GPU computes.
No GB10 runs on the runners or on the workstation, so the harness answers
with a stand-in of NVML that does the same
(tests/e2e/harness/harness.py, gb10_nvml); the interface, the route
/api/v1/system-stats and services.live_stats are the image's.
"""
import re

from playwright.sync_api import Page, expect

from conftest import PREFIX, PROXY_URL

APP = PROXY_URL + PREFIX + "/"
# the value and the filled width of the VRAM and the RAM gauge, read from one rendering of the panel
GAUGES = """panel => {
  const row = label => [...panel.querySelectorAll('div.gap-2')]
    .find(gauge => gauge.firstElementChild && gauge.firstElementChild.textContent === label)
  return ['VRAM', 'RAM'].map(label => {
    const gauge = row(label)
    return gauge && [gauge.title, gauge.lastElementChild.textContent, gauge.querySelector('[style]').style.width]
  })
}"""


def test_system_panel_shows_a_gpu_whose_memory_nvml_refuses(page: Page):
    # the first-run welcome dialog covers the interface until it was seen once
    page.add_init_script("localStorage.setItem('maestro_welcome_seen_v1', '1')")
    page.goto(APP)
    panel = page.locator(".studio-hardware")
    expect(panel).to_be_visible(timeout=15000)
    # the panel asks /api/v1/system-stats every 2 seconds
    gpu = panel.locator('[title^="GPU compute activity"]')
    expect(gpu).to_contain_text("96%", timeout=15000)
    expect(gpu).to_be_visible()
    readings = panel.get_by_title("GPU temperature and power draw", exact=False)
    expect(readings).to_be_visible()
    expect(readings).to_contain_text("61 °C")
    expect(readings).to_contain_text("79 W")
    expect(panel).not_to_contain_text("No NVIDIA GPU detected")
    # without CUDA in the harness, the memory gauge shows the memory of the system: the RAM gauge's figures
    memory = panel.locator('[title^="Memory of the system, which the GPU shares"]')
    expect(memory).to_be_visible()
    expect(memory).to_contain_text(re.compile(r"\d+\.\d / \d+ GB"))
    vram, ram = panel.evaluate(GAUGES)
    assert vram is not None, "the SYSTEM panel shows no VRAM gauge"
    assert vram[0].startswith("Memory of the system, which the GPU shares"), vram
    assert ram is not None, "the SYSTEM panel shows no RAM gauge"
    assert vram[1:] == ram[1:], f"the VRAM gauge shows {vram[1:]}, the RAM gauge {ram[1:]}"
