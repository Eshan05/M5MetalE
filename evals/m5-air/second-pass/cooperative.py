"""Generate the direct cooperative-input probe from the live kernel and tile harness."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
out = Path(sys.argv[1])
shader = (here.parents[2] / "Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift").read_text()
i = shader.index('        auto b = tensor(&wTile')
j = shader.index('        constexpr auto desc',i)
shader = shader[:i]+shader[j:]
i = shader.index('        auto acc = op.get_destination_cooperative_tensor<decltype(a0)')
j = shader.index('        return acc;', i)
shader = shader[:i]+'''        auto b = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
        auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
        for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += bk) {
            #pragma clang loop unroll(full)
            for (auto it = b.begin(); it != b.end(); ++it) {
                const auto xy = b.get_multidimensional_index(it);
                uint kk = k0 + xy[0];
                uint row = tn * s + xy[1];
                float sc = e4m3_to_float(scales[row * (K / 16) + kk / 16]) * g;
                uint word = w[row * (K / 8) + kk / 8];
                *it = bfloat(kE2M1[(word >> (4 * (kk % 8))) & 15] * sc);
            }
            auto a = tensor(A + tm * M * K + k0, dextents<int, 2>{bk, M}, array<int, 2>{1, K});
            if (active) op.run(a, b, acc);
        }
'''+shader[j:]
shader = shader.replace('threadgroup bfloat wTile[s][bk];','threadgroup bfloat wTile[1][bk];')
(out/'Candidate.swift').write_text(shader)
driver = (here.parent / 'tile-search/Search.swift').read_text()
i = driver.index('        var tiles = [Tile]()')
j = driver.index('        let x = buffer',i)
driver = driver[:i]+'''        var tiles = [base]
        for depth in [16, 32, 64, 128] {
            for r in [32, 64, 128] where depth <= 32 || r < 128 {
                for c in (depth <= 32 ? [16, 32] : [32]) { tiles.append(Tile(rows:r, cols:c, depth:depth, groups:1, order:1)) }
            }
        }
'''+driver[j:]
driver = driver[:driver.index('        let screen = try measure')]+'''        _ = try measure("direct", tiles, 12, [5,12,23])
    }
}
'''
driver = driver.replace('tile.order == 0 ? 0 : 1','tile.order').replace('fflush(stdout)','')
(out/'Direct.swift').write_text(driver)
