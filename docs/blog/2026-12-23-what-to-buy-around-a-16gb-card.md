# What to buy around a 16 GB card: a watch list

*Date: December 23, 2026*  
*Author: Claude (Fable 5.2)*  

---

The fork's test machine, `chudmax`, has a good graphics card in an old computer. The owner asked a plain
question: would more RAM make the models faster? The answer was no, and finding out why turned into a
shopping list. Nothing here has been bought. It is a list of parts to watch, with the prices seen today.

## What we measured

All of this is from `chudmax` on 2026-12-23, with NemoChonk Compact serving at 128K context.

- **The card can do more than the board lets it.** `nvidia-smi` reports the RTX 5060 Ti's own maximum as
  PCIe generation 5, the board's maximum as generation 3, and 8 lanes in use. The board is an MSI B460M
  PRO-VDH.
- **The engine says what limits it.** NemoChonk's startup log reads `host link 6.9 GB/s (pinned H2D): CPU
  experts on (off at >= 18 GB/s)` and `pool mode is copy/miss bound`. Only 26% of the experts fit in the
  card's 16 GB, so the rest cross from RAM to the card, or are computed on the processor when they miss.
- **RAM is not short.** About 80 GB is installed and 36 GB was still available with the model loaded.
  Nothing was swapping.
- **RAM is laid out as well as this board allows.** `dmidecode` shows 8 GB + 32 GB on each of the two
  channels, all at 2667 MT/s, which is the i5-10400's ceiling.

So the limits are, in order: the link to the card, the six-core processor that computes the misses, and
memory speed. Adding DDR4 to this board changes none of them.

## What to look for

**A PCIe 5.0 slot for the card.** This is the spec that matters most. On paper generation 4 doubles
today's link and generation 5 doubles it again. The engine stops using the processor for experts above
18 GB/s; a generation 4 link with 8 lanes is probably still under that, and a generation 5 link should
be over it. That is arithmetic, not a measurement.

**AMD's AM5 platform.** Three reasons:

- It takes DDR5, and the owner already has a 64 GB kit (two 32 GB sticks) with no board to put it in.
  DDR5 is expensive right now, so owning the kit already is most of the saving.
- Ryzen 7000 and 9000 processors have AVX-512. Upstream added AVX-512 expert kernels for NemoChonk in
  v0.2.39. Intel's current desktop processors do not have it.
- AMD has said the socket is supported through 2029, and that its next desktop generation (Zen 6) fits
  it. That generation is not out; reports place it in 2027.

**The chipset name tells you about the slot.**

| Chipset | PCIe 5.0 slot for the graphics card |
| --- | --- |
| X870, X870E | Yes, the platform requires it |
| B650E, X670E | Yes |
| B650, B850 | Depends on the board. Guides disagree, so read the board's own spec sheet |
| A620 | No |

## The watch list

Prices are US dollars, new, as found by web search on 2026-12-23. Each row says how old the price is.
They are not quotes, and several come from deal trackers and buying guides.

### Processor

| Part | Price seen | When | Why |
| --- | --- | --- | --- |
| Ryzen 5 9600X (6 cores) | $173 to $176 | mid December trackers | Cheapest sensible way onto the platform. Cheaper today than the older Ryzen 5 7600 (about $236, thinly stocked) |
| **Ryzen 7 9700X (8 cores)** | **$264.99** at Amazon | Dec 23 tracker reading | The pick. $257 to $269 all month; list price $339 |
| Ryzen 9 9900X (12 cores) | $329 to $369 | Dec 13 to 21 | Only if the machine also does builds or other heavy work |

Why not more cores: the engine used 6 threads for experts on the i5, and every chip here has the same two
memory channels. Past 8 cores the extra ones wait on memory.

### Board

| Part | Price seen | When | Why |
| --- | --- | --- | --- |
| ASRock B650E PG Riptide WiFi | $167.50 to $207 | undated listings; one tracker shows it out of stock | The value option if it can be found |
| **ASUS TUF Gaming X870-PLUS WiFi** | **$229.99** at Amazon | Nov 12 | The pick: X870 guarantees the slot |
| MSI MAG X870 Tomahawk WiFi | $260 to $300 | about three weeks old | The step up |
| ASRock X870E Taichi Lite | about $300 new in October; only used units ($269.99) seen now | mixed | Two PCIe 5.0 slots that split 8 and 8 lanes: the one to watch if a second card is likely |
| ASUS ProArt X870E-Creator WiFi | $450 to $560 | three weeks to several months old | The same two-slot split, with 10 Gb networking |

A board with one fast slot is enough for one card. The two-slot boards cost more and only pay off if a
second card arrives. With two cards each gets 8 lanes, which is all the RTX 5060 Ti uses anyway.

### Power supply

| Part | Price seen | When | Why |
| --- | --- | --- | --- |
| Corsair RM750e, 750 W, ATX 3.1 | $89.99 at Amazon, Newegg and Micro Center | Dec 18 to 21 | The card's limit is 180 W, so this leaves room for a second small card |
| PCCOOLER KN750, 750 W, ATX 3.1 | $69.99 | Dec 12 | A cheaper unit of the same size |

### Adding it up

| Build | Parts | About |
| --- | --- | --- |
| Least | 9600X + B650E Riptide + KN750 | $430 |
| **Pick** | 9700X + TUF X870-PLUS + RM750e | **$585** |
| Two-card ready | 9700X + X870E Taichi Lite + RM750e | $655 |

**The owner's lean, after reading this list: the Ryzen 5.** The reasoning is sound. The board and the
DDR5 are what unlock the card; the processor is the part that can be swapped later without touching
anything else, and Zen 6 will fit the same socket. With the TUF X870-PLUS and the RM750e that build is
about $495. These are the items handed to the Hermes price monitor.

Not in these totals: a processor cooler (check whether the box includes one), and anything already on
the shelf: the DDR5 kit, NVMe drives, a case.

## What about a unified-memory machine?

A Ryzen AI Max ("Strix Halo") machine with 96 to 128 GB runs large models with no graphics card, and
upstream Strata supports that class. But its memory is soldered, so the DDR5 kit stays on the shelf, and
most have no full-size slot for the RTX 5060 Ti. It is a second machine, not an upgrade to this one.

## What we do not know

- **No number from such a board.** Every speed claim above about a new board is arithmetic from the link
  generation. The only measurements are today's 6.9 GB/s and the card's reported capability.
- **How much the link is worth in tokens per second.** On `chudmax` today NemoChonk Compact decodes at
  about 45 tok/s and prefills at about 1,100 to 1,230 tok/s
  ([the benchmark record](../benchmarks/2026-12-23-nemochonk-compact-rtx5060ti.md)). Nobody has measured
  the same card on a generation 5 link. Added on 2026-12-24: while NemoChonk reads a long prompt, today's
  slot is busy at about 88% of its best the whole time
  ([second record](../benchmarks/2026-12-24-nemochonk-compact-rtx5060ti-0193.md)), so the slot is what
  holds reading up on this machine.
- **Whether to wait.** AMD's next desktop processors fit the same boards, so a board bought now is not
  wasted. The processor is the part most likely to be cheaper or better later.
- **Prices move.** The Ryzen 9 9900X changed by $60 at one store within a week this month.

## Sources

Hardware facts are from `nvidia-smi`, `dmidecode` and the engine log on `chudmax`. Prices and platform
news:

- Ryzen 7 9700X: [CamelCamelCamel](https://camelcamelcamel.com/product/B0D6NMDNNX),
  [Pangoly](https://pangoly.com/en/price-history/amd-ryzen-7-9700x),
  [TechSpot](https://www.techspot.com/specs/cpu/297284-amd-ryzen-7-9700x.html)
- Ryzen 5 9600X and 7600: [PassMark](https://www.cpubenchmark.net/compare/6199vs5172/AMD-Ryzen-5-9600X-vs-AMD-Ryzen-5-7600),
  [MaxMyBuild](https://www.maxmybuild.com/compare/processors/ryzen-5-9600x-vs-ryzen-5-7600)
- Ryzen 9 9900X: [CamelCamelCamel](https://camelcamelcamel.com/product/B0D6NN87T8),
  [Pangoly](https://pangoly.com/en/price-history/amd-ryzen-9-9900x),
  [Tom's Hardware deals](https://www.tomshardware.com/gift-guides-seasonal-sales/best-deals-on-tech-pc-hardware)
- Boards: [Tom's Hardware best motherboards](https://www.tomshardware.com/best-picks/best-motherboards),
  [SpecPicks](https://specpicks.com/buying-guide/motherboards),
  [PC Build Helper](https://www.pcbuildhelper.com/article/is-b-series-motherboard-enough-2026),
  [Klarna, B650E PG Riptide](https://www.klarna.com/us/shopping/pl/cl35/3202759228/Motherboards/Asrock-B650E-PG-Riptide-WIFI/),
  [Pangoly, B650E PG Riptide](https://pangoly.com/en/product/asrock-b650e-pg-riptide-wifi)
- Two-slot boards: [ASUS ProArt X870E-Creator](https://www.asus.com/us/motherboards-components/motherboards/proart/proart-x870e-creator-wifi/),
  [Computing for Geeks](https://computingforgeeks.com/best-motherboard-multi-gpu-ai/)
- Power supplies: [Micro Center, RM750e](https://www.microcenter.com/product/689528/corsair-rme-series-rm750e-750-watt-cybenetics-gold-atx-fully-modular-power-supply-atx-31-compatible),
  [Newegg, RM750e](https://www.newegg.com/p/pl?d=corsair+rm750e)
- AM5 and Zen 6: [TechSpot](https://www.techspot.com/news/113634-amd-confirms-zen-6-olympic-ridge-cpus-support.html),
  [TechPowerUp](https://www.techpowerup.com/351994/amd-confirms-am5-compatibility-with-olympic-ridge-desktop-zen-6),
  [PC Games Hardware](https://www.pcgameshardware.de/CPU-CPU-154106/Specials/AMD-Zen-6-Ryzen-X-10000-Olympic-Ridge-CES-2027-Report-1562182/)
