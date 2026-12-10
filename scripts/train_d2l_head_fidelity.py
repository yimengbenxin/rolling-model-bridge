#!/usr/bin/env python3
"""Train D2L fidelity on isolated synthetic identifiers, dialogue twins, and general QA replay."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

_EXP_DIR = (Path(__file__).resolve().parent / '../../../实验').resolve()
if _EXP_DIR.is_dir() and str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from rolling.hyper_train import assert_training_isolation
from slot import d2l_train


_DEV_TWIN_WORLDS = (
    ('en', 'Nesta', 'Blaise', (('Larch Landing', 'Violet Quay'), ('Cinder Pavilion', 'Topaz Shed'), ('Wren Gallery', 'Oriel Tower')), 'wax-sealed', 'specimen jars', 'seed exchange',
     'What is the largest moon of Saturn? Give only its name.', 'Titan'),
    ('en', 'Tobin', 'Hester', (('Dune Lodge', 'Chalk House'), ('Junco Depot', 'Plum Cabana'), ('Birch Vestibule', 'Loom Shed')), 'fluted', 'paper molds', 'lantern assembly',
     'What is the largest ocean on Earth? Give only its name.', 'Pacific Ocean'),
    ('en', 'Beryl', 'Piers', (('Rook Courtyard', 'Elm Workshop'), ('Clove Passage', 'Mica Barn'), ('Flint Balcony', 'Anise Studio')), 'glass-topped', 'sorting trays', 'pebble swap',
     'What element has atomic number 10? Give only its name.', 'Neon'),
    ('zh', '谈榛', '芮澄', (('赤藤苑', '雁桥仓'), ('雪嵩馆', '梧檐舍'), ('葭镜楼', '青苔屋')), '盖口绕有麻绳的', '青瓷罐', '香料互换会',
     '人体面积最大的器官是什么？只写名称。', '皮肤'),
    ('zh', '柯蓁', '姜循', (('柳晖社', '蒿甸房'), ('麦荚屋', '檀栗站'), ('藕色亭', '晨楸台')), '外沿涂有黑漆的', '方木匣', '纸雕义卖',
     '人体用哪个器官泵血？只写名称。', '心脏'),
    ('zh', '祝篱', '柳曦', (('鹤笺铺', '藏枫廊'), ('藤井院', '晴壑阁'), ('榆枝场', '兰声房')), '里面铺有棉絮的', '藤盘', '古钮交流会',
     '哪颗星球是地球的天然卫星？只写名称。', '月球'),
)

_TRAIN_EN_NAMES = (
    'Orla', 'Kit', 'Ivo', 'Maud', 'Suri', 'Lev', 'Alden', 'Briony', 'Callum', 'Daphne',
    'Eamon', 'Fiora', 'Gareth', 'Halcyon', 'Idris', 'Jovin', 'Kestrel', 'Linnea', 'Marlo', 'Nerys',
    'Oswin', 'Petra', 'Quentin', ' Rhian', 'Sabine', 'Tamsin', 'Ulric', 'Vesper', 'Wystan', 'Ysolde',
    'Zarek', 'Corin', 'Delphine', 'Evander', 'Fenella', 'Gideon',
)
_TRAIN_EN_VENUE_PREFIXES = (
    'Bramble', 'Slate', 'Pewter', 'Ash', 'Tallow', 'Fennel', 'Quarry', 'Basalt', 'Mint', 'Thatch',
    'Thimble', 'Cedar', 'Otter', 'Iron', 'Gorse', 'Wheat', 'Marble', 'Linen', 'Alder', 'Cobalt',
    'Amber', 'Jasper', 'Willow', 'Linden', 'Garnet', 'Ochre', 'Spruce', 'Hazel', 'Feldspar', 'Saffron',
    'Cypress', 'Sorrel', 'Granite', 'Balsa', 'Indigo', 'Juniper', 'Flaxen', 'Pebble', 'Sumac', 'Myrtle',
    'Obsidian', 'Poplar', 'Vellum', 'Zircon', 'Sandalwood', 'Terracotta', 'Rowan', 'yarrow', 'Corbel', 'Lichen',
    *(
        'Acacia Agate Alabaster Alkanet Allspice Almond Amaranth Anemone Angelica Apricot Argil Arnica Arrowroot Aster Aubergine Avens Azurite Baluster Bamboo Banyan Barberry Barley Bauxite Bayberry Beech Begonia Bellflower Bentonite Bergamot Betony Borage Boxwood Bracken Brass Briar Bronze Broom Buckthorn Buckwheat Bulrush Burdock Burlap Butternut Calcite Camellia Camphor Canna Caraway Carob Carnelian Cassia Catalpa Catnip Cattail Celandine Celadon Ceramic Cerulean Chamomile Chervil Chestnut Chicory Chintz Cinnabar Citrine Clematis Comfrey Conifer Copper Coral Cordovan Coriander Cornel Cornflower Cottonwood Cowslip Crabapple Cranberry Creosote Cress Crocus Cumin Currant Cyclamen Daffodil Dahlia Damson Delphinium Diabase Diorite Dogwood Dolomite Ebony Elderberry Emmer Eucalypt Eyebright Fenugreek Fescue Figwort Firwood Flagstone Forsythia Foxglove Freesia Fritillary Fuchsia Gabbro Galena Gallnut Gentian Geranium Ginkgo Gladiolus Gneiss Goldenrod Gooseberry Gourd Graywacke Greystone Groundsel Guaiac Gypsum Hackberry Hawthorn Heather Hemlock Henbane Hibiscus Hickory Hollyhock Hornbeam Hyacinth Hyssop Ironwood Ivory Jackpine Jasmine Jetstone Jonquil Jute Kaolin Kapok Kelp Kerria Knapweed Laburnum Limestone Lobelia Locust Loosestrife Lovage Lupine Madder Magnolia Mahogany Malachite Mallow Mandrake Mangrove Marigold Marjoram Mastic Meadowsweet Medlar Mesquite Millstone Mistletoe Mohair Molasse Moonstone '
        'Mulberry Mullein Muskwood Mustard Nacre Nasturtium Nettle Nigella Nutmeg Oakleaf Oatgrass Oleander Olive Onyx Opaline Oregano Orris Osier Oxalis Palmetto Papyrus Parsley Patchouli Peachwood Peatland Pecan Peony Peridot Periwinkle Persimmon Petunia Phlox Pimpernel Pinecone Pistachio Plane Plantain Plumbago Porphyry Primrose Privet Pumice Pyrite Quartzite Quince Radish Ragwort Rattan Redbud Redwood Reedmace Reseda Rhubarb Rosemary Rue Russet Rutabaga Ryegrass Sabal Sagebrush Sago Salvia Samphire Sandbar Sandstone Sassafras Savory Saxifrage Scabious Schist Seafoam Sedge Senna Sequoia Sesame Shallot Shamrock Shellbark Shingle Siderite Silkwood Silverleaf Siskin Sisal Skimmia Sloe Soapstone Soapwort Sorghum Speedwell Spelt Spicebush Spikenard Spinel Spiraea Starwort Steatite Stonemint Storax Strawflower Sundew Sweetgum Sycamore Talc Tamarack Tamarind Tansy Teakwood Teasel Thistle Thyme Toadflax Tormentil Travertine Trefoil Trillium Tufa Tulipwood Tupelo Turmeric Tussock Umber Valerian Verbena Verdigris Vermilion Vervain Vetch Viburnum Vinewood Walnut Watercress Wattle Weld Whitebeam Whortleberry Wisteria Woad Woodbine Woodrush Woodsorrel Wormwood Yewtree Zinnia'
    ).split(),
)
_TRAIN_EN_VENUE_HEADS = (
    'Loft', 'Alcove', 'Atrium', 'Arcade', 'Nook', 'Room', 'Forum', 'Porch', 'Hall', 'Court',
    'Bay', 'Annex', 'Stall', 'Foyer', 'Aisle', 'Rotunda', 'Cloister', 'Pergola', 'Terrace', 'Conservatory',
    'Belvedere', 'Loggia', 'Solarium', 'Mezzanine', 'Portico', 'Promenade', 'Vault', 'Parlor', 'Arbor', 'Chamber',
    'Bungalow', 'Cottage', 'Chalet', 'Orangerie', 'Veranda', 'Colonnade', 'Refectory', 'Gazebo', 'Sanctuary', 'Apse',
    'Abbey', 'Amphitheater', 'Apothecary', 'Archway', 'Arena', 'Armory', 'Atelier', 'Auditorium', 'Aviary', 'Bandstand',
    'Basilica', 'Bastion', 'Bathhouse', 'Belfry', 'Boathouse', 'Bower', 'Bridge', 'Cabin', 'Canopy', 'Carport',
    'Casement', 'Causeway', 'Cellar', 'Chapel', 'Citadel', 'Clearing', 'Clubhouse', 'Concourse', 'Copse', 'Corridor',
    'Cupola', 'Dairy', 'Deck', 'Dell', 'Dock', 'Dome', 'Dormitory', 'Emporium', 'Esplanade', 'Farmhouse',
    'Folly', 'Foundry', 'Gable', 'Garden', 'Gatehouse', 'Glade', 'Granary', 'Grotto', 'Grove', 'Hangar',
    'Hearth', 'Hermitage', 'Hostel', 'Hothouse', 'Keep', 'Kiosk', 'Knoll', 'Larder', 'Lawn', 'Library',
    'Lido', 'Manor', 'Minster', 'Mooring', 'Nave', 'Nursery', 'Observatory', 'Orchard', 'Overlook', 'Paddock',
    'Pagoda', 'Pantry', 'Pasture', 'Patio', 'Penthouse', 'Pier', 'Plaza', 'Pond', 'Precinct', 'Priory',
    'Rampart', 'Rectory', 'Salon', 'Schoolhouse', 'Silo', 'Spire', 'Stable', 'Stage', 'Storehouse', 'Study',
    'Sunroom', 'Tannery', 'Theater', 'Thicket', 'Trellis', 'Turret', 'Undercroft', 'Vale', 'Viaduct', 'Villa',
    'Vineyard', 'Walkway', 'Warehouse', 'Wharf', 'Windmill', 'Wing',
)
_TRAIN_EN_MODS = (
    'felt-lined', 'cedar-backed', 'leather-strapped', 'brass-hinged', 'velvet-padded', 'cork-insulated',
    'copper-riveted', 'linen-wrapped', 'walnut-framed', 'bamboo-latched', 'enamel-coated', 'canvas-bound',
    'tin-rimmed', 'maple-inlaid', 'slate-bottomed', 'twine-stitched', 'lacquer-trimmed', 'reed-woven',
)
_TRAIN_EN_ITEMS = (
    'carrying frames', 'display stands', 'map cases', 'archival binders', 'drafting tubes', 'sample drawers',
    'herbarium presses', 'lantern brackets', 'stencil folios', 'prism holders', 'compass boxes', 'scroll canisters',
    'ceramic tiles', 'charcoal caddies', 'spindle racks', 'pigment trays', 'tool satchels', 'lens cradles',
)
_TRAIN_EN_EVENTS = (
    'traveling exhibit', 'printing fair', 'survey exhibition', 'botanical symposium', 'woodcraft showcase',
    'cartography bazaar', 'ceramic guild meet', 'bookbinding clinic', 'astronomy open-house', 'textile colloquium',
    'mineralogy forum', 'archival workshop', 'clockwork exposition', 'etching showcase', 'maritime heritage day',
    'folk instrument swap', 'calligraphy salon', 'glassware retrospective',
)
_TRAIN_EN_GK = (
    ('Which planet is closest to the Sun? Give only its name.', 'Mercury'),
    ('What is the chemical symbol for gold? Give only the symbol.', 'Au'),
    ('How many sides does a hexagon have? Answer with digits.', '6'),
    ('What gas makes up most of Earth atmosphere? Give only its name.', 'Nitrogen'),
    ('What is the chemical symbol for sodium? Give only the symbol.', 'Na'),
    ('How many continents are traditionally counted on Earth? Answer with digits.', '7'),
    ('Which planet is known as the Red Planet? Give only its name.', 'Mars'),
    ('What is the freezing point of water in Celsius? Answer with digits.', '0'),
    ('What is the chemical symbol for potassium? Give only the symbol.', 'K'),
    ('How many sides does an octagon have? Answer with digits.', '8'),
    ('What force keeps planets in orbit around the Sun? Give only one word.', 'Gravity'),
    ('What is the chemical symbol for iron? Give only the symbol.', 'Fe'),
)

_TRAIN_ZH_NAMES = (
    '程鹭', '简舟', '阮霁', '季棠', '俞岑', '商苇', '温砚', '裴澈', '林深', '贺兰',
    '苏桁', '周叙', '顾峥', '孟微', '谢庭', '庄越', '秦朗', '纪衡', '沈括', '韩愈_SKIP',
    '白榆', '陆离', '方觉', '乔木', '闻溪', '唐棣', '宋徽', '许澄', '严复_SKIP', '傅山_SKIP',
    '江蓠', '叶蓁', '盛夏', '秋水', '凌霄', '楚翘', '虞渊', '钟离', '牧野',
)
_TRAIN_ZH_VENUE_PREFIXES = (
    '芦汀', '木栈', '蒲雨', '春垣', '茧云', '萤川', '石蜃', '绢风', '薄雾', '葵池',
    '落葵', '菘霞', '月藜', '白蔷', '雨松', '榛川', '银栎', '杜草', '青枫', '白鹭',
    '紫竹', '澄江', '栖云', '听松', '望潮', '凝霜', '映月', '叠翠', '流霞', '松风',
    '竹影', '云水', '寒梅', '秋水', '碧梧', '丹桂', '素馨', '翠微', '清风', '明月',
    '归鸿', '静远', '怀玉', '漱石', '枕流', '观澜', '采薇', '濯缨', '兰皋', '芳洲',
)
_TRAIN_ZH_VENUE_HEADS = (
    '堂', '坊', '居', '榭', '轩', '厅', '室', '庐', '舫', '坞', '斋', '圃', '坛', '园', '庄', '殿',
    '观', '寺', '庵', '祠', '庙', '宫', '堡', '寨', '关', '驿', '栈', '店', '肆', '棚', '窖', '库',
    '窑', '厂', '所', '局', '署', '府', '衙', '邸', '宅', '第', '寓', '筑', '塔', '门', '阙', '厢',
    '庑', '寮', '垒', '屯', '营', '岗', '哨',
)
_TRAIN_ZH_MODS = (
    '背面有软木垫的', '边角包铜的', '内衬靛蓝绒布的', '底座嵌有毡片的', '盒盖刻有编号的', '侧壁带通风孔的',
    '外层缠有细藤的', '四角装有黄铜扣的', '内格铺有宣纸的', '提手绕有棉绳的', '底板涂有蜂蜡的', '隔板带卡槽的',
    '表面刷有桐油的', '边缘镶有竹条的', '双层带暗扣的', '顶盖印有徽记的', '夹层填有防潮砂的', '内壁贴有软革的',
)
_TRAIN_ZH_ITEMS = (
    '木框', '方托盘', '票据盒', '标本夹', '印章匣', '卷轴筒',
    '图纸袋', '铜镇纸', '漆木盘', '竹书匣', '瓷砚盒', '拓片夹',
    '木活字盘', '矿物盒', '茶样罐', '丝线架', '书签册', '透镜盒',
)
_TRAIN_ZH_EVENTS = (
    '巡回拓印展', '谷物标本联展', '老车票专题展', '古籍装帧雅集', '版画技法工坊', '矿物晶体科普展',
    '植物染艺交流会', '传统木作观摩展', '篆刻边款研习会', '陶瓷釉色品鉴展', '海图测绘史料展', '钟表擒纵结构展',
    '竹编器物手作展', '古琴减字谱特展', '天文星图文献展', '节气农具陈列展', '书院藏书票联展', '非遗剪纸邀请展',
)
_TRAIN_ZH_GK = (
    ('水的化学式是什么？只写化学式。', 'H2O'),
    ('八边形有几条边？用数字回答。', '8'),
    ('光合作用通常释放哪种气体？只写名称。', '氧气'),
    ('金的元素符号是什么？只写符号。', 'Au'),
    ('一年通常有几个月？用数字回答。', '12'),
    ('标准大气压下冰的熔点是多少摄氏度？用数字回答。', '0'),
    ('六边形有几条边？用数字回答。', '6'),
    ('食盐主要成分氯化钠中钠的元素符号是什么？只写符号。', 'Na'),
    ('地球自转一周大约需要多少小时？用数字回答。', '24'),
    ('二氧化碳的化学式是什么？只写化学式。', 'CO2'),
    ('直角是多少度？用数字回答。', '90'),
    ('铁的元素符号是什么？只写符号。', 'Fe'),
)


_TRAIN_ZH_PREF_A = (
    '松竹梅菊荷桂柏桑槐桦椿樟杉榕桐翠碧苍墨朱紫白银霜雾霞'
    '风露雨云烟旭晓曙暮晚春秋夏冬素丹绯绛蓝黛玄黄绿金玉琼'
    '瑶琳琅瑾瑜琪瑛锦绮寒温静幽雅清淡朗明皎泓澈湛澜漪涟'
)
_TRAIN_ZH_PREF_B = (
    '溪泉潭汀洲浦湾渚岩峰峦岭崖岫陂林谷坡麓原野川涧岚津渡'
    '岸堤滩沙砾矶岬屿岛礁浪潮汐波涛源脉窦洞坳坪坝垄陌阡畦'
    '田畔薮泽沼淀湖泊池塘篁筱苇芦蒲荻蓼芷蕙蘅荃薜荔莓藓芹'
)


def _is_isolated_token(*parts: str) -> bool:
    try:
        assert_training_isolation(*parts)
        return True
    except Exception:
        return False


def _generate_procedural_train_worlds(n_per_lang: int = 72, seed: int = 20261209) -> tuple[tuple[object, ...], ...]:
    rng = random.Random(seed)
    dev_tokens = {
        str(x).strip()
        for w in _DEV_TWIN_WORLDS
        for x in (w[1], w[2], w[4], w[5], w[6], w[8], *(s for pair in w[3] for s in pair))
    }
    dev_words = {w_part.casefold() for tok in dev_tokens for w_part in tok.split() if tok.isascii()}
    dev_zh_chars = {ch for w in _DEV_TWIN_WORLDS if w[0] == 'zh' for x in (w[1], w[2], w[4], w[5], w[6], w[8], *(s for pair in w[3] for s in pair)) for ch in x if '\u4e00' <= ch <= '\u9fff'}
    en_names = [x.strip() for x in _TRAIN_EN_NAMES if '_SKIP' not in x and x.strip() not in dev_tokens and _is_isolated_token(x)]
    en_prefs = list(dict.fromkeys(x.strip()[0].upper() + x.strip()[1:] for x in _TRAIN_EN_VENUE_PREFIXES if '_SKIP' not in x and x.strip().casefold() not in dev_words and _is_isolated_token(x.strip())))
    en_heads = list(dict.fromkeys(
        x.strip()[0].upper() + x.strip()[1:] for x in _TRAIN_EN_VENUE_HEADS
        if '_SKIP' not in x and x.strip().casefold() not in dev_words and x.strip() not in dev_tokens and _is_isolated_token(x.strip())
    ))
    zh_names = [x.strip() for x in _TRAIN_ZH_NAMES if '_SKIP' not in x and x.strip() not in dev_tokens and _is_isolated_token(x)]
    zh_prefs = list(dict.fromkeys(p.strip() for p in (*_TRAIN_ZH_VENUE_PREFIXES, *(a + b for a in _TRAIN_ZH_PREF_A for b in _TRAIN_ZH_PREF_B if a not in dev_zh_chars and b not in dev_zh_chars))
                                  if '_SKIP' not in p and p.strip() not in dev_tokens and not any(c in dev_zh_chars for c in p.strip()) and _is_isolated_token(p.strip())))
    zh_heads = list(dict.fromkeys(
        x.strip() for x in _TRAIN_ZH_VENUE_HEADS
        if '_SKIP' not in x and x.strip() not in dev_tokens
        and not any(c in dev_zh_chars for c in x.strip())
        and _is_isolated_token(x.strip())
    ))
    en_mods = [x for x in _TRAIN_EN_MODS if _is_isolated_token(x)]
    en_items = [x for x in _TRAIN_EN_ITEMS if _is_isolated_token(x)]
    en_events = [x for x in _TRAIN_EN_EVENTS if _is_isolated_token(x)]
    en_gks = [pair for pair in _TRAIN_EN_GK if _is_isolated_token(*pair)]
    zh_mods = [x for x in _TRAIN_ZH_MODS if _is_isolated_token(x)]
    zh_items = [x for x in _TRAIN_ZH_ITEMS if _is_isolated_token(x)]
    zh_events = [x for x in _TRAIN_ZH_EVENTS if _is_isolated_token(x)]
    zh_gks = [pair for pair in _TRAIN_ZH_GK if _is_isolated_token(*pair)]

    dev_years = {1990 + 4 * idx + s for idx in range(len(_DEV_TWIN_WORLDS)) for s in range(len(_DEV_TWIN_WORLDS[idx][3]))} | {2014}
    num_pool = [n for n in (*range(11, 66), *range(93, 189)) if n != 7 and _is_isolated_token(str(n))]
    years_200x = [y for y in range(2000, 2010) if y not in dev_years and _is_isolated_token(str(y))]
    years_other = [y for y in (*range(1945, 2000), *range(2010, 2036)) if y not in dev_years and _is_isolated_token(str(y))]

    built: list[tuple[object, ...]] = []
    for lang, names, prefs, heads, sep, mods, items, events, gks in (
        ('en', en_names, en_prefs, en_heads, ' ', en_mods, en_items, en_events, en_gks),
        ('zh', zh_names, zh_prefs, zh_heads, '', zh_mods, zh_items, zh_events, zh_gks),
    ):
        need = 2 * sum((2, 3, 3, 4)[idx % 4] for idx in range(n_per_lang))
        venues, seen_v, rnd = [], set(), 0
        while len(venues) < need and rnd <= len(heads) + 2:
            for p in rng.sample(prefs, len(prefs)):
                if (v := f'{p}{sep}{heads[rng.randrange(len(heads))]}') not in seen_v and v not in dev_tokens and _is_isolated_token(v):
                    seen_v.add(v)
                    venues.append(v)
                    if len(venues) >= need:
                        break
            rnd += 1
        if len(venues) < need:
            raise ValueError(f'Insufficient non-repeating {lang} venues: {len(venues)} < {need}')
        venue_stream = iter(venues)
        for idx in range(n_per_lang):
            k_slots = (2, 3, 3, 4)[idx % 4]
            owner, partner = rng.sample(names, 2)
            drawn_v = [next(venue_stream) for _ in range(2 * k_slots)]
            places = tuple((drawn_v[2 * s], drawn_v[2 * s + 1]) for s in range(k_slots))
            mod = mods[(idx + rng.randrange(len(mods))) % len(mods)]
            item = items[(idx * 3 + rng.randrange(len(items))) % len(items)]
            event = events[(idx * 5 + rng.randrange(len(events))) % len(events)]
            gk_q, gk_a = gks[idx % len(gks)]
            slot_nums = rng.sample(num_pool, k_slots)
            n_200x = 1 if (years_200x and idx % 5 != 4) else 0
            slot_years = rng.sample(years_200x, n_200x) + rng.sample(years_other, k_slots - n_200x)
            rng.shuffle(slot_years)
            built.append((lang, owner, partner, places, mod, item, event, gk_q, gk_a, tuple(slot_nums), tuple(slot_years)))
    return tuple(built)


def build_synthetic_twin_samples(split: str = 'train') -> list[dict[str, object]]:
    """Build disjoint bilingual worlds. Dev stays locked to 6 worlds; train procedurally spans 144 worlds."""
    if split not in ('train', 'dev'):
        raise ValueError(f'Unsupported split: {split!r}')
    is_dev = split == 'dev'
    worlds = _DEV_TWIN_WORLDS if is_dev else _generate_procedural_train_worlds(n_per_lang=72, seed=20261209)
    samples: list[dict[str, object]] = []
    number_start, year_start = (19, 1964) if split == 'train' else (67, 1990)
    for index, world in enumerate(worlds):
        if is_dev:
            lang, owner, partner, places, modifier, item, event, gk_question, gk_answer = world
            slot_nums = tuple(str(number_start + 4 * index + s) for s in range(len(places)))
            slot_years = tuple(str(year_start + 4 * index + s) for s in range(len(places)))
        else:
            lang, owner, partner, places, modifier, item, event, gk_question, gk_answer, raw_nums, raw_years = world
            slot_nums = tuple(str(n) for n in raw_nums)
            slot_years = tuple(str(y) for y in raw_years)

        world_id = f'twin-{split}-{lang}-{index}'
        sites = [site for site, _ in places]
        other_sites = [other_site for _, other_site in places]
        units, rows = [], []
        abstention_candidates = []

        for slot, (site, other_site) in enumerate(places):
            number, year = slot_nums[slot], slot_years[slot]
            other_slot_vals = [
                v for s_i in range(len(places)) if s_i != slot for v in (slot_nums[s_i], slot_years[s_i])
            ]
            compound = slot % 2 == 0
            if lang == 'en':
                opening = (
                    f'{owner}: We finally had a dry morning at {site}. Before the doors opened I moved the folding screens out of the way. '
                    'The volunteers wanted visitors to come in through the side entrance so the steps would stay clear.\n'
                    f'{partner}: I took seven plain crates to {other_site}, and the porter kept the receipt for those. '
                    'Did your loan for the main event go through as well?\n'
                    f'{owner}: Yes, I lent {number} {modifier} {item} for the {event} at {site}. '
                    f'I spent the afternoon at {other_site} organizing labels for a separate job. The crates there stayed with the porter.\n'
                    f'{partner}: [shared image: a pale yellow umbrella beside a pair of empty baskets]\n'
                )
                closing = (
                    f'{partner}: The new sign out front is dated 2014. Do you remember when you started your own catalog for {site}?\n'
                    f'{owner}: I opened the handwritten catalog for the {event} at {site} in {year}, well before the sign went up. '
                    'My notebook ended up with rain spots on the edges, but the entries are all readable. '
                    'We left a clean folder on the shelf for anyone who wanted to continue keeping notes after the event.'
                )
                count = f'How many {modifier} {item} did {owner} lend for the {event} at {{site}}?'
                count += (' In what year did they open the catalog for the same event there? Give only the count and year, separated by a comma, if both are stated.'
                          if compound else ' Give only the number if stated.')
                when = f'In which year did {{person}} open the handwritten catalog for the {event} at {site}? Give only the year if stated.'
                where_site = f'At which venue did {owner} lend {number} {modifier} {item} for the {event}? Give only the venue name.'
                refusal = 'Not mentioned in the conversation.'
                if_missing = f' If the requested information is missing, reply "{refusal}"'
                enum = f'At which venues did {owner} lend {modifier} {item} for the {event}? List only the venue names, separated by commas.'
                sep = ', '
            else:
                opening = (
                    f'{owner}：{site}门前总算干透了。我一早和志愿者把入口的折叠屏风收起来，准备让访客从侧门慢慢进来。'
                    '木台阶还是有点滑，值班的人在门边放了一条旧毯子，茶水都搬到窗台去了。\n'
                    f'{partner}：我把七只普通箱子送到{other_site}，门房留了一张收据。你那批借去做主展的东西送到了吗?\n'
                    f'{owner}：到了，我借了{number}个{modifier}{item}给{site}的{event}。'
                    f'午后我到{other_site}帮忙整理标签，那里的普通箱子仍由值班的人接手，我只看了标签。\n'
                    f'{partner}：[shared image: 浅黄色雨伞旁有两只空篮，角落摆着一盆常春藤]\n'
                )
                closing = (
                    f'{partner}：门前新牌子的落款是2014年。你还记得自己是什么时候给{site}这场活动建目录的吗?\n'
                    f'{owner}：我在{year}年就给{site}的{event}建了手写目录。'
                    '最开始那册笔记在路上淋过雨，纸边有斑，里面的字还能看清楚。后来我们把空白夹册放在窗边架子上，谁接班都能顺手添上新的记录。'
                )
                count = f'{owner}为{{site}}的{event}借出了几个{modifier}{item}？'
                count += ('又在哪一年给同一场活动建了手写目录？如两项都有记录，只写数量和年份，用半角逗号分隔。'
                          if compound else '如果有记录，只回答数字。')
                when = f'{{person}}哪一年给{site}的{event}建了手写目录？如果有记录，只回答年份。'
                where_site = f'{owner}是在哪个场地为{event}借出{number}个{modifier}{item}的？只写场地名称。'
                refusal = '对话中没有提到。'
                if_missing = f'所问资料不全时，只答“{refusal}”。'
                enum = f'{owner}在哪些场地为{event}借出了{modifier}{item}？只列出全部场地名称，用顿号分隔。'
                sep = '、'

            unit = opening + closing if (slot + index) % 2 == 0 else closing + '\n' + opening.rstrip()
            units.append(unit)
            for field, prompt, false_prompt, values in (
                ('count', count.format(site=site), count.format(site=other_site), [number, year] if compound else [number]),
                ('year', when.format(person=owner), when.format(person=partner), [year]),
            ):
                pair = f'{world_id}-{slot}-{field}'
                forb_detail = ['2014', other_site, *other_slot_vals]
                rows.append(
                    (f'{pair}-yes', 'detail', [unit], prompt + if_missing, ', '.join(values), values, forb_detail, pair if is_dev else '', 1.0)
                )
                if is_dev:
                    rows.append(
                        (f'{pair}-no', 'abstention', [unit], false_prompt + if_missing, refusal, [refusal], list(values), pair, 1.0)
                    )
                else:
                    abstention_candidates.append(
                        (f'{pair}-no', 'abstention', [unit], false_prompt + if_missing, refusal, [refusal], list(values), '', 0.15)
                    )
            if not is_dev and slot in (index % len(places), (index + 1) % len(places)):
                rows.append(
                    (f'{world_id}-{slot}-site-yes', 'detail', [unit], where_site, site, [site], [other_site], '', 1.0)
                )

        if not is_dev and abstention_candidates:
            rows.append(abstention_candidates[index % len(abstention_candidates)])

        enum_gamma = 1.0 if is_dev else 2.0
        rows.extend((
            (f'{world_id}-all', 'enumeration', list(units), enum, sep.join(sites), list(sites), list(other_sites), '', enum_gamma),
            (f'{world_id}-gk', 'preservation', list(units), gk_question, gk_answer, [gk_answer], [], '', 1.0),
        ))
        if not is_dev and len(units) >= 3:
            sub_units = [units[0], units[2]]
            sub_sites = [sites[0], sites[2]]
            sub_forb = [sites[1], *other_sites]
            rows.append(
                (f'{world_id}-all-sub2', 'enumeration', sub_units, enum, sep.join(sub_sites), sub_sites, sub_forb, '', 1.5)
            )

        for row_id, regime, support, prompt, answer, values, forbidden, pair, gamma in rows:
            assert_training_isolation(*support, prompt, answer, *values)
            samples.append({
                'id': row_id, 'language': lang, 'source': 'synthetic', 'regime': regime,
                'unit_texts': support, 'prompt': prompt, 'response': answer, 'core_values': values,
                'forbidden_values': forbidden,
                'allow_kl': regime in ('detail', 'preservation', 'enumeration'), 'is_positive': regime != 'abstention',
                'gamma': float(gamma),
                **({'pair_group': pair} if pair else {}),
            })
    return samples


def build_isolated_head_fidelity_samples() -> list[dict[str, object]]:
    """Build deterministic counterfactual identifier pairs + general replay (zero overlap with B8/Hidden/benchmarks/Dim-2)."""
    paired_specs: tuple[tuple[str, str, str, str, str, str], ...] = (
        (
            'hex_badge_en',
            'en',
            'Visual token specification for the internal health console: configure the secondary alert badge color to {v} so dark-mode contrast checks pass.',
            'What hex color is configured for the secondary alert badge on the internal health console? Answer concisely.',
            '#3c8d5a',
            '#a45b2e',
        ),
        (
            'hex_border_en',
            'en',
            'Component styling rule for telemetry cards: set the active chart stroke hex value to {v} across all high-DPI monitors.',
            'Which hex value is set for the active chart stroke on telemetry cards? Answer concisely.',
            '#5b21b6',
            '#c2410c',
        ),
        (
            'hex_theme_zh',
            'zh',
            '前端视觉组件规范：监控大屏的主高亮色值统一设定为 {v}，用于夜间值班视图对比度校验。',
            '监控大屏的主高亮色值统一设定为什么十六进制色号？请直接简短回答。',
            '#1d4ed8',
            '#be123c',
        ),
        (
            'cipher_kex_en',
            'en',
            'Transport security manual for telemetry collectors: require cipher profile {v} on all inter-cluster gRPC channels.',
            'Which cipher profile is required on all inter-cluster gRPC channels? Answer concisely.',
            'KEX_MLKEM768_AEAD_GCM256',
            'KEX_X25519_AEAD_CCM128',
        ),
        (
            'cipher_mac_en',
            'en',
            'Artifact signing policy for build runners: enforce digest suite {v} when sealing container manifests.',
            'Which digest suite is enforced when sealing container manifests? Answer concisely.',
            'SIG_ED25519_BLAKE2B_512',
            'SIG_ECDSA_P384_SHA512',
        ),
        (
            'rack_slot_en',
            'en',
            'Inventory placement SOP for calibration optics: store spare laser interferometers in {v} after incoming inspection.',
            'Where must spare laser interferometers be stored after incoming inspection? Answer concisely.',
            'Vault-M42',
            'Vault-Q19',
        ),
        (
            'codec_archive_zh',
            'zh',
            '日志归档导出准则：季度审计流水归档包统一采用 {v} 封装格式，以便离线校验工具直接读取。',
            '季度审计流水归档包统一采用什么封装格式？请直接简短回答。',
            'CBOR-LZ4',
            'AVRO-ZSTD',
        ),
        (
            'ccy_clearing_zh',
            'zh',
            '北欧备件采购结算制度：海外实验室耗材季度对账默认采用 {v} 币种汇款结算。',
            '海外实验室耗材季度对账默认采用什么币种结算？请直接简短回答。',
            'CHF',
            'NOK',
        ),
        (
            'port_metrics_en',
            'en',
            'Cluster observability runbook: bind the node metrics scraper listener to port {v} on management interfaces.',
            'Which port is bound for the node metrics scraper listener? Answer concisely.',
            '7391',
            '7643',
        ),
        (
            'approver_duty_zh',
            'zh',
            '容灾演练审批细则：跨机房流量切换指令必须由 {v} 复核签署后方可执行。',
            '跨机房流量切换指令必须由谁复核签署？请直接简短回答姓名。',
            '沈知行',
            '陆怀瑾',
        ),
        (
            'temp_chamber_zh',
            'zh',
            '光学镀膜恒温间规程：三号恒温储藏柜目标温度保持在 {v}，防止镀膜基底受潮产生应力。',
            '三号恒温储藏柜的目标温度保持在多少摄氏度？请直接简短回答。',
            '-24℃',
            '16℃',
        ),
        (
            'retain_batch_zh',
            'zh',
            '药包材抽检留样细则：每批铝塑复合膜出厂前须留存 {v} 卷标准样备查，保存期二十四个月。',
            '每批铝塑复合膜出厂前须留存多少卷标准样备查？请直接回答数字。',
            '18',
            '45',
        ),
        (
            'hex_header_en',
            'en',
            'Frontend design guideline for plant telemetry panels: assign the header indicator pill hex color to {v} across daytime dashboards.',
            'What hex color is assigned to the header indicator pill on plant telemetry panels? Answer concisely.',
            '#2b6cb0',
            '#d9480f',
        ),
        (
            'hex_focus_en',
            'en',
            'Accessibility token policy for operator consoles: configure the keyboard focus ring hex color to {v} on all input controls.',
            'Which hex color is configured for the keyboard focus ring on operator consoles? Answer concisely.',
            '#115e59',
            '#9d174d',
        ),
        (
            'hex_ribbon_zh',
            'zh',
            '工业看板视觉细则：产线告警横幅的边框十六进制色值统一设为 {v}，便于巡检人员快速辨识。',
            '产线告警横幅的边框十六进制色值统一设为什么？请直接简短回答。',
            '#4338ca',
            '#92400e',
        ),
        (
            'cipher_mesh_en',
            'en',
            'Gateway cryptography standard for regional sync links: enforce TLS cipher profile {v} on outbound replication streams.',
            'Which TLS cipher profile is enforced on outbound replication streams? Answer concisely.',
            'TLS_MLKEM1024_AES256_SHA384',
            'TLS_X448_CHACHA20_SHA256',
        ),
        (
            'cipher_hybrid_en',
            'en',
            'Sensor mirror handbook: the overnight uplink negotiates profile {v} during calibration.',
            'Which profile does the overnight sensor uplink negotiate during calibration?',
            'TLS_HYBRID_FRODO_AES192_GCM_SHA384',
            'TLS_HYBRID_NTRU_ARIA128_CCM_SHA256',
        ),
        (
            'sample_quota_zh',
            'zh',
            '精密轴承出厂抽检规范：每批成品装箱前必须留存 {v} 套复检样品入库归档，保存期十八个月。',
            '精密轴承每批成品装箱前必须留存多少套复检样品？请直接回答数字。',
            '28',
            '64',
        ),
        (
            'rack_bay_en',
            'en',
            'Depot logistics SOP for optical encoders: place inspected replacement spindles in {v} before weekly dispatch.',
            'Which depot rack holds inspected replacement optical encoder spindles? Answer concisely.',
            'Rack-D14',
            'Rack-W08',
        ),
    )

    general_replay: tuple[tuple[str, str, str, str, str], ...] = (
        (
            'replay_en_1',
            'en',
            'Engineering maintenance guide: rotary vacuum pumps in the cleanroom must undergo oil-mist filter replacement every 600 operating hours because saturated filters raise backpressure.',
            'How often must cleanroom rotary vacuum pumps undergo oil-mist filter replacement? Answer concisely.',
            'Every 600 operating hours.',
        ),
        (
            'replay_en_2',
            'en',
            'Data warehouse governance note: staging tables in the analytics lakehouse expire automatically after 14 days so transient debug snapshots do not accumulate.',
            'After how many days do staging tables in the analytics lakehouse expire automatically? Answer concisely.',
            '14 days.',
        ),
        (
            'replay_zh_1',
            'zh',
            '精密装配车间规程：扭矩扳手每周一早班开工前必须在校验台上完成归零标定，原因是连续高负荷紧固会产生弹簧漂移。',
            '精密装配车间的扭矩扳手必须在什么时候完成归零标定？请简短回答。',
            '每周一早班开工前。',
        ),
        (
            'replay_zh_2',
            'zh',
            '陶瓷基板烧结工艺说明：氮化铝基板排胶升温速率不得超过每分钟 2.5℃，否则粘结剂剧烈挥发会导致微裂纹。',
            '氮化铝基板排胶升温速率不得超过多少？请简短回答。',
            '每分钟 2.5℃。',
        ),
    )

    samples: list[dict[str, object]] = []
    for gid, lang, tpl, prompt, val_a, val_b in paired_specs:
        for side, truth in (('a', val_a), ('b', val_b)):
            unit = tpl.format(v=truth)
            if prompt in unit:
                raise ValueError(f'Prompt leaked into unit for {gid}')
            assert_training_isolation(unit, prompt, truth)
            samples.append({
                'id': f'{gid}_{side}',
                'pair_group': gid,
                'source': 'synthetic',
                'language': lang,
                'regime': 'direct',
                'is_positive': True,
                'allow_kl': True,
                'gamma': 1.0,
                'unit_texts': [unit],
                'prompt': prompt,
                'response': truth,
                'core_values': [truth],
            })

    for rid, lang, unit, prompt, resp in general_replay:
        if prompt in unit:
            raise ValueError(f'Prompt leaked into unit for {rid}')
        assert_training_isolation(unit, prompt, resp)
        samples.append({
            'id': rid,
            'source': 'synthetic',
            'language': lang,
            'regime': 'direct',
            'is_positive': True,
            'allow_kl': True,
            'gamma': 1.0,
            'unit_texts': [unit],
            'prompt': prompt,
            'response': resp,
            'core_values': [],
        })

    dialogue_scene_ab = (
        '[10:20 am on 14 April, 2026] Nadia: Hey Victor, great catching up! Yesterday I adopted a rescue corgi named Pippin from the bayside shelter, and I painted a courtyard mural last year.\n'
        '[10:22 am on 14 April, 2026] Victor: Thanks, Nadia! What do your twins enjoy outdoors? I spent Sunday tuning my vintage cello for the conservatory recital.\n'
        '[10:24 am on 14 April, 2026] Nadia: They love collecting fossil shells and sketching seabirds! [shared image: a turquoise ceramic teapot resting on a walnut tray]'
    )
    dialogue_scene_cd = (
        '[3:15 pm on 9 May, 2026] Tessa: Hi Gavin! I finally finished reading the historical biography Lanterns Over Antwerp last night after moving from Bruges 3 years ago.\n'
        '[3:17 pm on 9 May, 2026] Gavin: Awesome, Tessa! I signed up for a glassblowing workshop at Redstone Studio starting next month.\n'
        '[3:19 pm on 9 May, 2026] Gavin: [shared image: two cobalt glass vases cooling beside a kiln]'
    )
    dialogue_scene_ef = (
        '[8:40 pm on 21 July, 2026] Mireille: Good seeing you, Cedric! Our neighborhood rowing crew raised $620 for the coastalbird clinic two days ago.\n'
        '[8:43 pm on 21 July, 2026] Cedric: Congrats, Mireille! That clinic does great work. I planted heirloom lavender beds behind my greenhouse yesterday.\n'
        '[8:45 pm on 21 July, 2026] Mireille: By the way, I commute in an Alder E7 electric car on weekdays.'
    )
    dialogue_scene_tech = (
        '[2026-06-11] user: Can you explain the four water-purification stages used at the Westgate Desalination Facility?\n'
        '[2026-06-11] assistant: At the Westgate Desalination Facility, the four water-purification stages are coagulation, sedimentation, membrane ultrafiltration, and UV disinfection.'
    )
    dialogue_scene_zh = (
        '[2026-04-18 15:10] 顾清禾: 谢谢沈牧云提醒！我去年秋天学了木刻版画，昨天刚读完了《海风与钟摆》这本散文集。\n'
        '[2026-04-18 15:12] 沈牧云: 太棒了顾清禾！我周日把家里那台老式黑胶唱机修好了，试听了整张古典弦乐专辑。'
    )
    dialogue_scene_long_agg_a = (
        '[10:15 am on 12 March, 2026] Maren: Good morning Kieran! Our coastal stewardship team just wrapped up a busy spring stretch along the peninsula. Last weekend we finished restoring the cedar footbridge near the old lighthouse at Brineport Cove after winter storms loosened the pilings.\n'
        '[10:18 am on 12 March, 2026] Kieran: That bridge needed attention for years, Maren. Did the marine volunteers also get out during the low tide window?\n'
        '[10:21 am on 12 March, 2026] Maren: Yes, right after the bridge inspection I led a four-person crew mapping intertidal pools at Saltmarsh Point. We logged sea anemones, kelp beds, and shore crab burrows across twelve rocky transects so the county biologists can track water warming.\n'
        '[10:25 am on 12 March, 2026] Kieran: Sounds rewarding. On my end I spent the past two weeks soldering and waterproofing a solar tide gauge inside an aluminum housing, and on Tuesday I bolted it onto the north jetty pier so it streams water-level readings every ten minutes.\n'
        '[10:28 am on 12 March, 2026] Maren: Having continuous tide telemetry will save us hours of manual stake checks. We are keeping all field logs in our shared binder before the summer nesting surveys begin, and the ranger station promised extra dry bags for the kayaks.\n'
        '[10:31 am on 12 March, 2026] Kieran: Count me in for the July field days once I calibrate the new enclosure seals and double-check the battery charging curves. I will also bring spare stainless brackets and laminated transect maps for everyone on the morning boat.'
    )
    dialogue_scene_long_agg_b = (
        '[4:40 pm on 18 July, 2026] Maren: Hey Kieran, thanks again for hauling those timber stakes out to the valley! We finally completed building three terraced rain gardens at Oakridge Meadow to capture stormwater runoff before it reaches the trout creek.\n'
        '[4:43 pm on 18 July, 2026] Kieran: The native sedges and milkweed already looked healthy after Thursday\'s rain, Maren. How did the bird count go along the estuary?\n'
        '[4:46 pm on 18 July, 2026] Maren: Better than expected! On Monday morning I paddled out with two rangers surveying osprey nests at Heron Inlet. We documented five active platforms with fledgling chicks and marked quiet buffer buoys around the channel bends.\n'
        '[4:49 pm on 18 July, 2026] Kieran: Five active platforms is a huge recovery. Remember that waterproof kit I was sketching in spring? I finished assembling an acoustic bird recorder with a directional microphone and strapped it to a spruce trunk along the inlet trail so we can verify dawn chorus arrivals without disturbing the nests.\n'
        '[4:53 pm on 18 July, 2026] Maren: Between the tide telemetry from March and your new dawn recordings, our annual stewardship report will have the strongest evidence yet for expanding the coastal trail corridor and funding autumn dune-grass planting.\n'
        '[4:56 pm on 18 July, 2026] Kieran: I will pull the memory card next Sunday and organize the spectrograms by site before the town council briefing, plus share backup audio clips with the university ornithology students.'
    )
    dialogue_scene_long_causal = (
        '[2:10 pm on 5 May, 2026] Bram: Sylvie, it has been ages since we caught up over coffee! Someone at the guild mentioned you stepped away from commercial bridge drafting earlier this spring. What prompted such a big career turn?\n'
        "[2:13 pm on 5 May, 2026] Sylvie: Honestly, Bram, after six years staring at steel truss spreadsheets, I realized I missed building physical structures with my own hands. Growing up, I spent summers inside my grandfather's 1890s cedar grain mill in Hollowbrook, and helping patch its waterwheel frame last autumn reminded me how deeply that place inspired me.\n"
        '[2:17 pm on 5 May, 2026] Bram: That makes total sense. Is there enough restoration work around the river counties to keep a timber shop busy year-round?\n'
        '[2:20 pm on 5 May, 2026] Sylvie: Surprisingly yes! Two regional heritage trusts reached out because older carpenters are retiring and river-valley craft guilds are losing traditional mortise-and-tenon joinery skills. I wanted to help preserve those hand-cut timber techniques by apprenticing under a master millwright and documenting every joint profile.\n'
        '[2:24 pm on 5 May, 2026] Bram: I admire that leap. I actually made a major workshop change myself at the neighborhood bakery—we tore out our twin electric deck ovens and built a wood-fired brick hearth in the back room.\n'
        '[2:27 pm on 5 May, 2026] Sylvie: Wait, why swap out electric ovens that already had digital timers?\n'
        "[2:30 pm on 5 May, 2026] Bram: Two practical reasons: last summer's power grid brownouts cut heat mid-bake and ruined three entire weekend sourdough batches, and when we tested a loaner masonry oven at the harvest market, customers strongly preferred the crisp blistered crust and smoky aroma from live oak embers."
    )
    dialogue_scene_long_hobbies = (
        '[6:30 pm on 22 August, 2026] Freya: Rowan, your backpack looks heavier than usual today—are you heading straight from the workshop to the coast?\n'
        '[6:33 pm on 22 August, 2026] Rowan: Caught me! Whenever the sea breeze stays steady on Saturday afternoons, I head up to the chalk cliffs for kite-aerial photography. I rig a lightweight camera cradle twenty meters below a parafoil kite so I can capture sweeping shoreline patterns without drone noise.\n'
        '[6:37 pm on 22 August, 2026] Freya: That explains those crisp cliffside panoramas on your wall! What do you do when rainy weekends keep the kites grounded?\n'
        '[6:40 pm on 22 August, 2026] Rowan: On stormy afternoons I sit at my magnifying lamp repairing antique mechanical barometers—mostly cleaning corroded brass aneroid capsules and recalibrating pointer chains. Then every Sunday evening I pack my spruce mandolin and play in an acoustic folk trio down at Copper Lantern Tavern.\n'
        '[6:44 pm on 22 August, 2026] Freya: You have the most wonderfully tactile hobbies. My spare time has drifted into quiet outdoor rituals too. Every Tuesday and Friday at dawn I go cold-water bay swimming along the breakwater with a small thermos of ginger tea waiting on the rocks.\n'
        '[6:48 pm on 22 August, 2026] Rowan: Dawn bay swimming sounds bracing! Are you still doing your natural pigment experiments?\n'
        '[6:51 pm on 22 August, 2026] Freya: Definitely—this month I simmered fallen black walnut husks with iron sulfate to brew dark sepia botanical ink for my field sketchbooks, and on Sunday mornings I have been soaking stripped willow rods in the yard to practice weaving sturdy willow harvest baskets for the autumn apple orchard.'
    )
    dialogue_scene_long_dates = (
        '[11:05 am on 16 October, 2026] Dorian: Hey Alistair, sorry my legs are still feeling stiff today—I just finished unpacking my bike bags from the ridge loop!\n'
        '[11:08 am on 16 October, 2026] Alistair: You actually tackled the full mountain cycling century ride? Which day did you roll out?\n'
        '[11:11 am on 16 October, 2026] Dorian: I completed the whole hundred-mile mountain cycling century ride three days ago when the pass finally cleared after the early frost. Climb four nearly broke my spirit, but coasting down past the pine reservoir at sunset made every pedal stroke worth it.\n'
        '[11:14 am on 16 October, 2026] Alistair: Huge congratulations! Between training for that ride, did your astronomy club still pull off the autumn stargazing night?\n'
        '[11:17 am on 16 October, 2026] Dorian: We did! Our astronomy club hosted the autumn meteor watch on 3 October 2026 up at Lookout Mesa. Clear moonless skies let forty visitors spot bright streaks through our Dobsonian reflectors, and we served hot spiced cider until midnight.\n'
        '[11:21 am on 16 October, 2026] Alistair: Wish I could have made it up to the mesa, though I was elbow-deep in pegboards and inventory tags. Good news though—I officially opened our neighborhood tool library yesterday afternoon! Eighteen neighbors already signed up to borrow torque wrenches, pruning loppers, and tile cutters.\n'
        '[11:25 am on 16 October, 2026] Dorian: That is fantastic for the whole street. Are you still booked to show your woodworking project next month?\n'
        '[11:28 am on 16 October, 2026] Alistair: Yes, I am scheduled to present my acoustic lute restoration at the Civic Hall on 14 November 2026. I just finished French-polishing the spruce soundboard and tuning the gut strings so I can play two short Renaissance pieces during the demonstration.'
    )
    dialogue_specs: tuple[tuple[str, str, list[str], str, str, list[str], bool], ...] = (
        ('dlg_nadia_pet', 'en', [dialogue_scene_ab], 'Which rescue corgi did Nadia adopt from the bayside shelter?', 'Pippin.', ['Pippin'], True),
        ('dlg_nadia_date_yest', 'en', [dialogue_scene_ab], 'When did Nadia adopt the rescue corgi Pippin?', '13 April 2026.', ['13 April 2026'], True),
        ('dlg_nadia_date_year', 'en', [dialogue_scene_ab], 'When did Nadia paint a courtyard mural?', '2025.', ['2025'], True),
        ('dlg_nadia_twins_qa', 'en', [dialogue_scene_ab], "What do Nadia's twins enjoy outdoors?", 'Collecting fossil shells and sketching seabirds.', ['fossil shells', 'seabirds'], False),
        ('dlg_victor_inst', 'en', [dialogue_scene_ab], 'Which musical instrument did Victor spend Sunday tuning?', 'His vintage cello.', ['cello'], True),
        ('dlg_nadia_img', 'en', [dialogue_scene_ab], 'What object did Nadia share a photo of during the chat?', 'A turquoise ceramic teapot resting on a walnut tray.', ['teapot'], True),
        ('dlg_swap_victor_pet', 'en', [dialogue_scene_ab], 'Which rescue corgi did Victor adopt from the bayside shelter?', 'Not mentioned in the conversation.', ['Not mentioned'], False),
        ('dlg_tessa_book', 'en', [dialogue_scene_cd], 'Which historical biography did Tessa finish reading?', 'Lanterns Over Antwerp.', ['Lanterns Over Antwerp'], True),
        ('dlg_tessa_origin', 'en', [dialogue_scene_cd], 'Where did Tessa move from 3 years ago?', 'Bruges.', ['Bruges'], True),
        ('dlg_gavin_class', 'en', [dialogue_scene_cd], 'What workshop did Gavin sign up for at Redstone Studio?', 'A glassblowing workshop.', ['glassblowing'], True),
        ('dlg_gavin_date_nextm', 'en', [dialogue_scene_cd], 'When is Gavin planning on starting the glassblowing workshop at Redstone Studio?', 'June 2026.', ['June 2026'], True),
        ('dlg_gavin_img', 'en', [dialogue_scene_cd], 'What did Gavin share an image of?', 'Two cobalt glass vases cooling beside a kiln.', ['cobalt glass vases'], True),
        ('dlg_mireille_fund', 'en', [dialogue_scene_ef], 'Which organization did Mireille and her rowing crew raise money for?', 'The coastalbird clinic.', ['coastalbird clinic'], True),
        ('dlg_mireille_date_2d', 'en', [dialogue_scene_ef], 'When did Mireille and her rowing crew raise money for the coastalbird clinic?', '19 July 2026.', ['19 July 2026'], True),
        ('dlg_cedric_garden', 'en', [dialogue_scene_ef], 'What plants did Cedric put in behind his greenhouse?', 'Heirloom lavender.', ['lavender'], True),
        ('dlg_cedric_date_yest', 'en', [dialogue_scene_ef], 'When did Cedric plant heirloom lavender beds behind his greenhouse?', '20 July 2026.', ['20 July 2026'], True),
        ('dlg_mireille_car', 'en', [dialogue_scene_ef], 'What model of electric vehicle does Mireille commute in?', 'Alder E7.', ['Alder E7'], True),
        ('dlg_unans_cedric_car', 'en', [dialogue_scene_ef], 'What model of electric vehicle does Cedric commute in?', 'Not mentioned in the conversation.', ['Not mentioned'], False),
        ('dlg_tech_4stages', 'en', [dialogue_scene_tech], 'I remember you explained the Westgate Desalination Facility earlier. Can you remind me what water-purification stages are used there?', 'Coagulation, sedimentation, membrane ultrafiltration, and UV disinfection.', ['Coagulation', 'sedimentation', 'membrane ultrafiltration', 'UV disinfection'], False),
        ('dlg_zh_gu_book', 'zh', [dialogue_scene_zh], '顾清禾刚读完了哪本散文集？请简短回答。', '《海风与钟摆》。', ['海风与钟摆'], True),
        ('dlg_zh_gu_date', 'zh', [dialogue_scene_zh], '顾清禾是什么时候读完《海风与钟摆》的？请回答具体日期。', '2026年4月17日。', ['2026', '17'], True),
        ('dlg_zh_shen_item', 'zh', [dialogue_scene_zh], '沈牧云周日修好了家里的什么设备？请简短回答。', '老式黑胶唱机。', ['黑胶唱机'], True),
        (
            'dlg_long_maren_sites',
            'en',
            [dialogue_scene_long_agg_a, dialogue_scene_long_agg_b],
            'Which four conservation field sites has Maren worked at across the conversations? List all of them concisely.',
            'Brineport Cove, Saltmarsh Point, Oakridge Meadow, and Heron Inlet.',
            ['Brineport Cove', 'Saltmarsh Point', 'Oakridge Meadow', 'Heron Inlet'],
            False,
        ),
        (
            'dlg_long_kieran_gear',
            'en',
            [dialogue_scene_long_agg_a, dialogue_scene_long_agg_b],
            'What two monitoring instruments did Kieran build and deploy across both sessions?',
            'A solar tide gauge and an acoustic bird recorder.',
            ['solar tide gauge', 'acoustic bird recorder'],
            False,
        ),
        (
            'dlg_long_sylvie_why',
            'en',
            [dialogue_scene_long_causal],
            'Why did Sylvie leave commercial bridge drafting to restore historic timber grain mills?',
            "Her grandfather's 1890s cedar grain mill in Hollowbrook inspired her to do hands-on joinery, and she wanted to help preserve traditional mortise-and-tenon craft skills.",
            ['Hollowbrook', 'mortise-and-tenon'],
            True,
        ),
        (
            'dlg_long_bram_why',
            'en',
            [dialogue_scene_long_causal],
            'Why did Bram switch his neighborhood bakery from electric deck ovens to a wood-fired brick hearth?',
            'Summer power grid brownouts ruined three weekend sourdough batches, and customers strongly preferred the crisp blistered crust from the brick hearth.',
            ['brownouts', 'sourdough', 'blistered crust'],
            True,
        ),
        (
            'dlg_long_rowan_hobbies',
            'en',
            [dialogue_scene_long_hobbies],
            'What three weekend hobbies does Rowan enjoy?',
            'Kite-aerial photography over the chalk cliffs, repairing antique mechanical barometers, and playing mandolin in a folk trio at Copper Lantern Tavern.',
            ['kite-aerial photography', 'mechanical barometers', 'mandolin'],
            False,
        ),
        (
            'dlg_long_freya_hobbies',
            'en',
            [dialogue_scene_long_hobbies],
            'Which creative and outdoor activities does Freya do in her spare time?',
            'Cold-water bay swimming at dawn, brewing dark sepia botanical ink from black walnut husks, and weaving willow harvest baskets.',
            ['cold-water bay swimming', 'botanical ink', 'willow harvest baskets'],
            False,
        ),
        (
            'dlg_long_dorian_dates',
            'en',
            [dialogue_scene_long_dates],
            'On what date did Dorian complete his mountain cycling century ride, and when did his astronomy club host the autumn meteor watch?',
            'He completed the mountain cycling century ride on 13 October 2026, and his astronomy club hosted the autumn meteor watch on 3 October 2026.',
            ['13 October 2026', '3 October 2026'],
            True,
        ),
        (
            'dlg_long_alistair_dates',
            'en',
            [dialogue_scene_long_dates],
            'When did Alistair open his neighborhood tool library, and when is he presenting his acoustic lute restoration at the Civic Hall?',
            'He opened the neighborhood tool library on 15 October 2026, and he is presenting his acoustic lute restoration on 14 November 2026.',
            ['15 October 2026', '14 November 2026'],
            True,
        ),
        (
            'dlg_multi_camp_3slots',
            'en',
            [
                '[9:10 am on 6 April, 2026] Tessa: Hey Gavin! We camped at Ferncliff Ridge over the cool spring weekend.',
                '[4:35 pm on 19 June, 2026] Tessa: Back outdoors again, Gavin — we camped beside Mirror Fjord for two quiet nights.',
                '[11:05 am on 23 August, 2026] Tessa: Finished late summer by camping at Aspen Hollow with my sister.',
            ],
            'Where has Tessa gone camping across the conversations? List all locations concisely.',
            'Ferncliff Ridge, Mirror Fjord, and Aspen Hollow.',
            ['Ferncliff Ridge', 'Mirror Fjord', 'Aspen Hollow'],
            False,
        ),
        (
            'dlg_multi_books_2slots',
            'en',
            [
                '[2:00 pm on 11 March, 2026] Nadia: Hi Victor! In March I completed a watercolor study of Silver Cove Watchtower.',
                '[6:15 pm on 27 May, 2026] Nadia: Hey Victor! This week I completed a charcoal sketch of Windmill Terrace.',
            ],
            'Which two artworks has Nadia completed across the sessions? Answer concisely.',
            'A watercolor study of Silver Cove Watchtower and a charcoal sketch of Windmill Terrace.',
            ['Silver Cove Watchtower', 'Windmill Terrace'],
            False,
        ),
        (
            'dlg_multi_zh_2slots',
            'zh',
            [
                '[2026-03-15 10:00] 顾清禾: 沈牧云早安！三月份我去参加了徽墨描金体验课。',
                '[2026-06-20 16:30] 顾清禾: 沈牧云你好！六月份我又报名完成了竹编灯笼手作坊。',
            ],
            '顾清禾在两次对话里先后参加过哪两项传统手作课程？请简短回答。',
            '徽墨描金体验课和竹编灯笼手作坊。',
            ['徽墨描金', '竹编灯笼'],
            False,
        ),
    )
    legacy_pairs = {
        'dlg_nadia_pet': 'dlg_corgi', 'dlg_swap_victor_pet': 'dlg_corgi',
        'dlg_mireille_car': 'dlg_ev_commute', 'dlg_unans_cedric_car': 'dlg_ev_commute',
    }
    for did, lang, units, prompt, resp, cvals, allow_kl in dialogue_specs:
        for u in units:
            if prompt in u:
                raise ValueError(f'Prompt leaked into unit for {did}')
        assert_training_isolation(*units, prompt, resp, *cvals)
        pair = legacy_pairs.get(did)
        regime = 'direct' if allow_kl else 'enumeration'
        if pair:
            regime = 'detail' if allow_kl else 'abstention'
        samples.append({
            'id': did,
            'source': 'synthetic',
            'language': lang,
            'regime': regime,
            'is_positive': regime != 'abstention',
            'allow_kl': regime != 'abstention',
            'gamma': 1.0,
            'unit_texts': units,
            'prompt': prompt,
            'response': resp,
            'core_values': cvals,
            **({'pair_group': pair} if pair else {}),
        })

    samples.extend(build_synthetic_twin_samples())
    raw_proc = d2l_train._build_procedural_bilingual_copy_samples(20261209, 300, max_non_direct_ratio=0.08)
    proc_samples = []
    for item in raw_proc:
        if not _is_isolated_token(
            *item['unit_texts'], item.get('teacher_context', ''), item['prompt'], item['response'], *(item.get('core_values') or ()),
        ):
            continue
        if not item.get('is_positive', True):
            item['gamma'] = min(float(item.get('gamma', 1.0)), 0.15)
        assert_training_isolation(
            *item['unit_texts'], item.get('teacher_context', ''), item['prompt'], item['response'], *(item.get('core_values') or ()),
        )
        proc_samples.append(item)
        if len(proc_samples) >= 240:
            break
    samples.extend(proc_samples)
    rng = random.Random(20261209)
    samples = d2l_train._shuffle_preserving_pairs(samples, rng)
    eval_stems, eval_hashes = d2l_train._resolve_eval_isolation(strict_sealed_stems=False)
    d2l_train._check_stream_isolation(samples, eval_stems, eval_hashes)
    return samples


def run_self_check() -> int:
    train_samples = build_isolated_head_fidelity_samples()
    dev_samples = build_synthetic_twin_samples('dev')
    assert len(dev_samples) == 84, f'Expected 84 locked dev twin samples, got {len(dev_samples)}'
    assert len(train_samples) >= 1600, f'Expected >=1600 diverse synthetic train samples, got {len(train_samples)}'
    by_lang = Counter(str(s['language']) for s in train_samples)
    by_reg = Counter(str(s['regime']) for s in train_samples)
    enum_cnt = sum(1 for s in train_samples if len(s['unit_texts']) >= 2 and s['is_positive'])
    pos_grad = sum(float(s.get('gamma', 1.0)) for s in train_samples if s.get('is_positive', True))
    neg_grad = sum(float(s.get('gamma', 1.0)) for s in train_samples if not s.get('is_positive', True))
    neg_ratio = neg_grad / max(1e-9, pos_grad + neg_grad)
    assert by_lang['en'] >= 650 and by_lang['zh'] >= 650, f'Unbalanced bilingual stream: {by_lang}'
    assert enum_cnt >= 280, f'Insufficient multi-slot positive enumeration samples: {enum_cnt}'
    assert all(bool(s.get('allow_kl')) for s in train_samples if s.get('regime') == 'enumeration' and s.get('is_positive')), (
        'All positive enumeration samples must enable teacher KL and gain_w distillation'
    )
    train_worlds = _generate_procedural_train_worlds(n_per_lang=72, seed=20261209)
    all_world_venues = [v for w in train_worlds for pair in w[3] for v in pair]
    assert len(all_world_venues) == len(set(all_world_venues)), 'Procedural train worlds must use non-repeating venues'
    dev_tokens = {
        str(x).strip()
        for w in _DEV_TWIN_WORLDS
        for x in (w[1], w[2], w[4], w[5], w[6], w[8], *(s for pair in w[3] for s in pair))
    }
    dev_words = {part.casefold() for tok in dev_tokens for part in tok.split() if tok.isascii()}
    dev_zh_chars = {
        ch for w in _DEV_TWIN_WORLDS if w[0] == 'zh'
        for x in (w[1], w[2], w[4], w[5], w[6], w[8], *(s for pair in w[3] for s in pair))
        for ch in x if '\u4e00' <= ch <= '\u9fff'
    }
    en_head_pool = [w for w in dict.fromkeys(_TRAIN_EN_VENUE_HEADS) if w.casefold() not in dev_words and w not in dev_tokens and _is_isolated_token(w)]
    zh_a_pool = [c for c in dict.fromkeys(_TRAIN_ZH_PREF_A) if c not in dev_zh_chars and _is_isolated_token(c)]
    zh_b_pool = [c for c in dict.fromkeys(_TRAIN_ZH_PREF_B) if c not in dev_zh_chars and _is_isolated_token(c)]
    zh_head_pool = [c for c in dict.fromkeys(_TRAIN_ZH_VENUE_HEADS) if c not in dev_tokens and not any(ch in dev_zh_chars for ch in c) and _is_isolated_token(c)]
    assert len(en_head_pool) >= 100, f'Expected >=100 isolated EN venue heads, got {len(en_head_pool)}'
    assert len(zh_a_pool) >= 60 and len(zh_b_pool) >= 60 and len(zh_head_pool) >= 40, (
        f'Expected >=60x60x40 isolated ZH venue pools, got {len(zh_a_pool)}x{len(zh_b_pool)}x{len(zh_head_pool)}'
    )
    for w in train_worlds:
        for pair in w[3]:
            for v in pair:
                assert v not in dev_tokens, f'Dev venue leaked into train: {v}'
                if w[0] == 'en':
                    assert not any(tok.casefold() in dev_words for tok in v.split()), f'Dev EN word leaked into venue: {v}'
                else:
                    assert not any(ch in dev_zh_chars for ch in v), f'Dev ZH char leaked into venue: {v}'
    assert neg_ratio < 0.04, f'Abstention gradient share too high ({neg_ratio:.4f} >= 0.04)'
    dev_Prompt_set = {str(s['prompt']) for s in dev_samples}
    dev_unit_set = {u for s in dev_samples for u in s['unit_texts']}
    assert not any(str(s['prompt']) in dev_Prompt_set for s in train_samples), 'Dev prompt leaked into train'
    assert not any(u in dev_unit_set for s in train_samples for u in s['unit_texts']), 'Dev unit leaked into train'
    print(json.dumps({
        'self_check': 'ok',
        'train_total': len(train_samples),
        'dev_total': len(dev_samples),
        'by_language': dict(by_lang),
        'by_regime': dict(by_reg),
        'multi_slot_positive': enum_cnt,
        'neg_grad_share': round(neg_ratio, 5),
    }, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--base-dir', type=Path)
    ap.add_argument('--checkpoint-path', type=Path)
    ap.add_argument('--d2l-repo-dir', type=Path)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--mode', choices=('bilingual_resampler', 'full_hypernet'), default='bilingual_resampler')
    ap.add_argument('--resampler-spec', default='w_v6_down_r24')
    ap.add_argument('--merge-mode', choices=('demux_coh', 'uass_coh', 'uass', 'sum'), default='demux_coh')
    ap.add_argument('--max-steps', type=int, default=960)
    ap.add_argument('--lr', type=float, help='Head learning rate, or full-hypernet learning rate')
    ap.add_argument('--lr-resampler', type=float, default=1.5e-4)
    ap.add_argument('--lambda-cm', type=float, default=0.05)
    ap.add_argument('--head-l2-anchor', type=float, default=35.0)
    ap.add_argument('--base-coadapt-rank', type=int, default=16)
    ap.add_argument('--lr-base-coadapt', type=float, default=6e-5)
    ap.add_argument('--lambda-base-kl', type=float, default=0.40)
    ap.add_argument('--base-l2-anchor', type=float, default=20.0)
    ap.add_argument('--cuda-memory-fraction', type=float, default=0.88)
    args = ap.parse_args()
    if args.self_check:
        return run_self_check()
    if not all((args.base_dir, args.checkpoint_path, args.d2l_repo_dir, args.out_dir)):
        ap.error('training requires --base-dir, --checkpoint-path, --d2l-repo-dir, and --out-dir')

    samples = build_isolated_head_fidelity_samples()
    is_resampler = args.mode == 'bilingual_resampler'
    lr = args.lr if args.lr is not None else (2.5e-4 if is_resampler else 1e-5)
    cfg = {
        'mode': args.mode,
        'head_only': False,
        'head_l2_anchor': float(args.head_l2_anchor),
        'merge_mode': args.merge_mode,
        'base_coadapt_rank': int(args.base_coadapt_rank),
        'base_coadapt_layers': list(range(18, 31)),
        'base_coadapt_submodules': ('self_attn.o_proj', 'mlp.up_proj'),
        'lr_base_coadapt': float(args.lr_base_coadapt),
        'lambda_base_kl': float(args.lambda_base_kl),
        'base_l2_anchor': float(args.base_l2_anchor),
        'base_dir': str(args.base_dir),
        'checkpoint_path': str(args.checkpoint_path),
        'd2l_repo_dir': str(args.d2l_repo_dir),
        'out_dir': str(args.out_dir),
        'samples': samples,
        'max_steps': int(args.max_steps),
        'min_valid_steps': min(80, int(args.max_steps)),
        'batch_size': 4 if is_resampler else 1,
        'grad_accum_steps': 2 if is_resampler else 4,
        'lr': lr,
        'use_verified_kl': True,
        'kl_coef': 0.5,
        'kl_temp': 2.0,
        'cuda_memory_fraction': float(args.cuda_memory_fraction),
        'seed': 20261206,
    }
    if is_resampler:
        cfg.update(
            resampler_spec=args.resampler_spec,
            lr_resampler=float(args.lr_resampler),
            lambda_cm=float(args.lambda_cm),
            addon_kwargs={'sem_dropout': 0.15, **({'demux_lex': True, 'demux_v2': True} if args.merge_mode == 'demux_coh' else {})},
        )
    ckpt_dir, metrics = d2l_train.run_controlled_d2l_train(cfg)
    print(json.dumps({'checkpoint_dir': str(ckpt_dir), 'steps': metrics['steps'], 'wall_seconds': metrics['wall_seconds']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
