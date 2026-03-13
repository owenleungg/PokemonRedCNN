import numpy as np

# addresses from PRET pokered.sym 
ADDR_IS_IN_BATTLE = 0xD057
ADDR_PARTY_COUNT = 0xD163
ADDR_OBTAINED_BADGES = 0xD356
ADDR_CUR_MAP = 0xD35E
ADDR_Y_COORD = 0xD361
ADDR_X_COORD = 0xD362
ADDR_EVENT_FLAGS = 0xD747

# party struct: 44 (0x2C) bytes per mon. base for mon 1 is 0xD16B
# offsets: +1,+2 = current hp (2 bytes), +0x21 = level, +0x22,+0x23 = max hp (2 bytes)
PARTY_MON_BASE = 0xD16B
PARTY_STRUCT_SIZE = 0x2C
HP_OFFSET = 1
LEVEL_OFFSET = 0x21
MAX_HP_OFFSET = 0x22

EVENT_FLAGS_BYTES = 8 # 8 bytes

RAM_DIM = 26


def read_ram_vector(pyboy) -> np.ndarray:
    # read and normalize ram into a fixed-size float32 vector for the context head
    mem = pyboy.memory
    out = []

    # 6 scalars: map_id, x_coord, y_coord, in_battle, party_count, obtained_badges
    map_id = mem[ADDR_CUR_MAP]
    x_coord = mem[ADDR_X_COORD]
    y_coord = mem[ADDR_Y_COORD]
    in_battle = 1.0 if mem[ADDR_IS_IN_BATTLE] != 0 else 0.0
    party_count = min(6, mem[ADDR_PARTY_COUNT])
    badge_count = min(8, bin(mem[ADDR_OBTAINED_BADGES]).count("1"))

    out.extend([
        map_id / 255.0,
        x_coord / 255.0,
        y_coord / 255.0,
        in_battle,
        party_count / 6.0,
        badge_count / 8.0,
    ])

    # 6 hp ratios: hp/max_hp, 0 if slot empty or max_hp==0
    for i in range(6):
        base = PARTY_MON_BASE + i * PARTY_STRUCT_SIZE
        hp = mem[base + HP_OFFSET] + (mem[base + HP_OFFSET + 1] << 8)
        max_hp = mem[base + MAX_HP_OFFSET] + (mem[base + MAX_HP_OFFSET + 1] << 8)
        if max_hp > 0 and i < party_count:
            out.append(min(1.0, hp / max_hp))
        else:
            out.append(0.0)

    # 6 levels: 0-100 scale, 0 if slot empty
    for i in range(6):
        base = PARTY_MON_BASE + i * PARTY_STRUCT_SIZE
        if i < party_count:
            level = mem[base + LEVEL_OFFSET]
            out.append(min(1.0, level / 100.0))
        else:
            out.append(0.0)

    # 8 event flags: 0-1 scale
    for j in range(EVENT_FLAGS_BYTES):
        out.append(mem[ADDR_EVENT_FLAGS + j] / 255.0)

    return np.array(out, dtype=np.float32)
