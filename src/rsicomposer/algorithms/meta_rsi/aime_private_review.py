"""Private preparation-time task review. Never place this index or its labels in policy context.

Keys are SHA-256 of the *unmodified UTF-8 statement*, not an ID, answer or normalized text.
Each value names the solved mathematical task, not a lexical topic. The positive relation below
was reviewed for these exact 60 pinned 2025/26 statements and 32 default development rows only.
An edit, new row or unsupported proposal supplies no new disjointness evidence.
"""
from hashlib import sha256
import re


# Factual curator annotations for the official normalized editions used by prepare_aime.
_TASKS = {
    '26a263ad81138dbfb41647a1e55af77c0b8ab02d4b051fc23722a7f0c403535d': 'positional-base-divisors',
    '3f55fba10d99fd167d58e8b8497cfc04d69f37aa54ca942276608ea69ff7e5cc': 'reflected-polygon-area',
    '58fe37dacfbee8e6f8e9e090778365b2f4acdf05c8d74c6373b727ea90cf766e': 'colour-occupancy-assignment',
    '348fa6beaf77fee3986117dbe82bd4d0a45560898f056da72bf166dcbf6364c5': 'lattice-conic',
    '20a4b9569c0c5a6f21720f0ee4c84dd26e2d146c11200eb3ea0274b1cc70264d': 'digit-permutation-divisibility',
    'f862f0368b2ad1a8459a02663dad9474cb8d907be3263542ca5b39b0154eba39': 'tangent-trapezoid',
    'e5391454ee1ae2dba04ebe27493b09e17d0681305dea39eab9ef7da22434c818': 'random-pair-order',
    '0412b80ad1a49c53292d0612113f1d9310762a39159d3e1a87c8722b0e4ef0bf': 'complex-locus',
    '066aabf25bd4fb22cb62dcb9c8193e15d89d2319125cf50dd08fdf7b7057190d': 'rotated-conic',
    '7e76250549ad86d0db64a501d47ddd85df4274833e2241ab875bfad847d292ad': 'sudoku-grid-fill',
    '5218a0e717b22dddeef8cce9d3d1d1051a5030902d52ab4ca9f2cc79037ec444': 'periodic-function-intersections',
    '9df369a8ad5157c8960a7aeae493810098269864c996d06a3c5854cb1d0bdabf': 'plane-solid-section',
    'c4257795097d17aed1521c5eb5353f09981a5f92549338c6358f33d8c49fae22': 'random-chord-regions',
    'a3bcb4f0a11d25cf3f9d7d052647274a553a9052a49c83ab013e5c8617bb96e5': 'metric-pentagon',
    'e41ea154b2eaaa8b272e4bf4207608466807527a9d707886121ad98a9ce3a90f': 'ordered-cubic-congruence',
    'c9f868cddbefd2798885d302901cb8344676642840c391ed9635224c73376e57': 'triangle-area',
    '5456f4190495febfb1f94a7d2d888184560c0d311d09f9ba8df0213172a769b7': 'polynomial-divisibility',
    '4e99fa9b8c42a5b73d3b86e10e8cca6ab929fc054cefa02a1c78f18417172064': 'graph-edge-colouring',
    '9dc773c6ff4f68277eb1864c30d88758ad472718747033bed75a284a1a8f76a9': 'logarithmic-product',
    'f61e610fb78079a93cc0b1b91feded563ba8e445e6933acf74d20945af951986': 'triangle-angulation',
    '968c36665d072e238b091a67bd67b91fd5e581219feffd1da56ee7fff4ff43b5': 'tangent-circles',
    'cf1d5f761ce5942a44355ce05b1e490f24b35819a1402366dae26f95c1c8474f': 'subset-lcm-probability',
    '459c0b9eb4ccdcbf64baa1a70cba19869d652a1999966f43284c9c97c0d04b6b': 'greedy-coin-optimality',
    '3e8f6b46d3c48cf5d4b407d971e725608a18f835cb96e96156299f5096abaf8a': 'trigonometric-tangencies',
    'a2999ecfa8f9a767855b7b43e2968173df904b4759e6510f5093ec701e028674': 'seating-adjacency',
    '1d6318c3bffdd04aff2f9503b43f64eb63367f40b8c2117575ac7890f3ed4c8e': 'polygon-matching',
    'd3e05e3bf85696649fe4030478871ffa8e8b8805b6d47421f2bffecd7a085e4e': 'polygon-metric',
    'de56c94a8e485ecafd89d9dc1b40a677a3fc4999d9a36101a661e03a71214572': 'rational-recurrence',
    '3b18835d3533ad5dedfe647d97bc40f92ad93ab28148c37bd8fc787c33d35df6': 'triangle-area',
    'f0eb22e114cdf88937bb21794102e0e980cbcf54fb332df22c402b06307f26c2': 'rational-extrema',
    '4d866680f9238c0ae6b14d41fc7250d041d6c5073ed167b043ff1d059a7f7252': 'relative-speed',
    '2822569975bbb1eca16464b01ebb61ac8d516951613263501e4ea3c72d6fc24b': 'digit-palindrome-sum',
    '0e674f51e84de55e0a402f23a5868dc118bd759b384f88327adabedd30359771': 'sphere-disk-area',
    'cba4eb5fe5dc6660eb2b921df9b91f8ca2bf981690eb13cf24b8ca0328026544': 'integer-factorizations',
    'f3d797442d90f75da78d4de8adc1dde8b1c6c5d2f062cbea2ab1724b799ea1c5': 'rotations',
    '7968ea2f49d404309e79bbbd485d0c4c5f2dc1413bec889119a4cc6251f7d04b': 'logarithmic-equation',
    'b80bbab3f94de75f4cbc76a84dc900950d3eb6a073a6f5919be8e4a4f2493ec4': 'permutation-order',
    'e6ea64827cab6b0e5ea58a6cfd651f5cd9f67898ef4deba8dc00694112ddfdc0': 'modular-divisors',
    '5e99c1f8e33f1b510b11d7fc16b0bae4b7e0490025846f054c47a56b4d807196': 'dice-occupancy',
    '6a666186a52a223a807dca774d8600ddd754317a65c040fca538f139b291e6df': 'rotated-polygon-area',
    'f2f2d976fb29b00497dea783e22226e3e022a414cf90835c48a6288c4b69b8dc': 'grid-gradient',
    '1eaadd490abe9a9c07dc10eb4fac5e05b97c24d65c2e02a14ccc3e4f0b50c457': 'circle-projection',
    'f98aacf1abda30569f77e7dcc1e8d936c8e784a36a5620f23b853634b3cb41b4': 'binomial-progression-divisibility',
    'c6d3cf210a1369fe78a590f41f1a9af4c031eb6fbd7d35f207fc2a1d75c96174': 'metric-pentagon',
    '5cc894a0e8a6612ba07b7e6fe563daf51272ff819a870986e670e24988996a76': 'grid-loop-cover',
    '77bffe9f7e54fd6d480fe3f354595843f5001e7299e4678702be06d0fad2dd9e': 'arithmetic-progressions',
    '8742f9e6848458bd91c32c5f61373f3015eb0d57c008ce4cfa82ef3f14de3f50': 'grid-walks',
    'bce9ef2f43a9f59bfbeb6d3e67e282575e4ebd7161a4af81c2f9ad00c47621fd': 'metric-pentagon',
    '7a1a552fa3c096a71865d62acc6577acf5af49fe3cc1be5eccbd345de4af233d': 'numeral-base-fixed-points',
    '652b177c71e8a583a04222f1e1f23f913224e1baea41ffb0a6a6d6b539cfe77d': 'urn-probability',
    'f3d7b78d243a1a500bf8f0ef91a3ecfff3ebc894a9f7c2c0ff45a6151704de96': 'parabola-tangency',
    'ac19f76765b0b6b88561c352a15c7ce8fda91067b243a418b37ac6852d051ae8': 'dice-stopping',
    'd47975ec2ba3a7dd24ecf47f98f9937eb10943b94448b27957fe2cb60fdc7a7f': 'triangle-metric',
    '7443669f7e9038ecbaa20040585b634dda36623e0129c5fb18d9e5cf895db73e': 'reciprocal-repunit-series',
    '6bdae3f09de1c3f5732458b499be935266b99f1139743499744f3f9a9255a9eb': 'triangle-metric',
    'd5d04c315dcc2b451b820c59ee09cbbf2f8f0e03b89d9bae9c47b8acff903823': 'cubic-roots',
    '51697b0daa5c5889c487c06dadb3f5279afe64889481e0a7f1380610894980fc': 'tetrahedron-metric',
    'f969f616feb3991ffa601424596bb0b7924fa9d62c3f58c6ba9d8552361294ea': 'set-neighbour-matchings',
    'cda72262349e722276e8339a5c7cbef06aae7d30da94a83221cb7b84e6a223cf': 'signed-compositions',
    '8ff9e9f62f235d5f18f547a5165fc6ace0d2c516ade3d3c9b39b919dfb71128e': 'cyclic-ternary-tuples',
    'f785f38899d11791997f4c396dcf950e2979673d372c77988fd0379684b00927': 'logarithmic-equations',
    '7b153bafd54a08d1c6b5bdadef9a19102a5c003302b9bdc8a6967bb173c60562': 'prime-difference-graph-triangles',
    '0ad93fe26435b76d88ad58a85b362d95dd75d96aace3338e0572268d3451a357': 'rational-fraction-equation',
    '5a51def1060dd0095f962a5f40ab88f0fec556e1df0ae56875da2bb712a2df56': 'tangent-spheres',
    '21db44a1eb19aba4568c77a3a1c623e7e57485539a76265b43902887364f6ef3': 'list-order-statistics',
    '9953faa061a9a1ac342b22c9d0fd425d6e4b9dc333c02099a2ff822dafbcef87': 'clock-configuration-walk',
    'ff87a2102c1306454be6971f889b8bdc3029ec474c559e919e00233bcb4bb41f': 'grid-chip-maximality',
    '7f3d2be0982807560fb814e16f111ef6e38f04e32a108355530732c9c64c22fb': 'bounding-spheres',
    'b6477a2dd119dcc12482e51ab21f5dc9aa7c78b432a714e9a2f39d73af354081': 'postage-coverage',
    '10da6e1013dd331d8461e11fe2519c3a391e377718596b44e8bcff77b5adc6a1': 'distinct-remainders',
    'b0dd5c5ca3f5c6fe3279b6b867b1f47095cae459cf46b917119fc337d2d5298a': 'polygon-rectangles',
    '5e45c847ddbce76ba84b33cdee3d35dd09812b41368e85e6e0ba7b96120ccd63': 'random-point-region',
    'f5054bddbceb72ac6c61ce53fe2b866d112c368be41390bcf2d25f0bc03589aa': 'cyclotomic-product',
    '6067792c8f234eeecc4eee46362a7fca14ac98273de73c5fe19374f7f5f47491': 'factorial-square-divisors',
    'c0aff28b8c4a645b43550e5d0d3fabf80ff7528b406514fcd898152683edce36': 'lattice-path-turns',
    'bb57bbb4f19d36094fcb0392d8ef63461045fac1aa02c1bc063102c072f3452a': 'unit-segment-envelope',
    'd7c47fba84b4bcd1b0fac5a069b1924a7827f3b015be620b42ae4c4e729d33b3': 'inclusion-exclusion-population',
    '3c4b599aa92bcd8347ba4bbf4a1bf1fc265c43dd6cc93810df56af814fc2a619': 'tangent-torus',
    '692d35427467a74f07dff2b65afbcc2874995945b5ee044320ff04af46ca3187': 'digit-base-square',
    '43afc8d2eb636c35477cc9ac8f1db3563134d10673beb9fb808c45dbc3021e51': 'logarithmic-equations',
    '678459392e8fe3cca572db010f513251893a15814fb5e147c8508d0604347014': 'double-base-palindrome',
    '9e1011c565d3bc4ee83768098f21246820fa627878dc6629eafeea5975657db3': 'quadratic-floor-sum',
    '89a3d7b0f4c73a63119f6c1a2bec8ed68f39a8f5d4a3e5ebb12d89eb8b47e857': 'polynomial-integer-triples',
    'ad23fef347688bb5d8b6d411290f48205d4cdcf4232768a34771da0dc44e621c': 'triangle-angles',
    '7d2b9ecfeeda92b9e2676414566a0300c9239ff15fac1139ad56d6c35c9d84fc': 'maximal-element-set-count',
    '7b9d893478d94bb05960b8c2221c8d9c33c2effaa9eab96ba2146c5e00657a4a': 'population-ratios',
    '16d57ecb12815215423d769e8cb8cb36adeebb725fa55aff6b172a5437be3267': 'quadratic-interpolants',
    '25439df8808910c4678706b55d78665dc69c139c7d86cd94dff9c06beefb8491': 'ellipse-optimization',
    '5650d2a0767a53a577e51aab7a9b3cafb4f91562ad2544bb088c6cfc577cf364': 'cyclic-rectangle-metric',
    'ddafd9469a5e8782cd203f4a79b9f2cb01626758b9ad4faeecf57c2c9dbd513a': 'subset-consecutive-pair',
    '015197614be4299c0d123c77d987526109a9b3b9a79f8568636d29c775323e24': 'rotated-colour-symmetry',
    'a168049ec8096d6bf0d451aeb6f835a32a77652d73516e066fb9d0217e70abce': 'constrained-grid-fill',
}

# Approved train tasks: digit-token frequency over a complete interval, and an individual
# binomial coefficient. These are neither counting constrained numerals nor testing modular
# divisibility of a *sum* of binomial coefficients over an arithmetic progression.
_TRAIN = {
    '084440c25d9eff74ab62747ee7d93ffe809c54b2a3673ccc164370d30ac89bdf': 'interval-digit-frequency',
    '46b115cce1b0b64327d483410a1a9feeb5831efa4345accdaae149acc0b24406': 'single-binomial-coefficient',
}

# The exact wire language used by materialize_task; do not match a substring, instructions,
# loosely normalized paraphrases, or a different arithmetic operation. The small reviewed
# subfamily is an unordered triple from nine distinct residues in F_23, with a linear sum.
_TRIPLE = re.compile(r'Let S = \{(0|[1-9][0-9]?)((?:, (?:0|[1-9][0-9]?)){8})\}\. '
                     r'How many 3-element subsets of S have a sum that leaves remainder '
                     r'(0|[1-9][0-9]?) when divided by 23\?')


def candidate_goal(prompt):
    if goal := _TRAIN.get(sha256(prompt.encode()).hexdigest()):
        return goal
    match = _TRIPLE.fullmatch(prompt)
    if match:
        values = [int(x) for x in (match[1] + match[2]).split(', ')]
        if int(match[3]) < 23 and values == sorted(set(values)) and values[-1] < 23:
            return 'three-residue-subset'
    return None


# Positive review is closed over these specific problem signatures. Merely adding a digest
# or coining a different tag in _TASKS must never authorize clearance.
_DISTINCT_OBJECTS = frozenset('''
arithmetic-progressions bounding-spheres circle-projection clock-configuration-walk colour-occupancy-assignment
complex-locus constrained-grid-fill cubic-roots cyclic-rectangle-metric cyclotomic-product dice-occupancy
dice-stopping ellipse-optimization factorial-square-divisors graph-edge-colouring greedy-coin-optimality
grid-chip-maximality grid-gradient grid-loop-cover grid-walks inclusion-exclusion-population
integer-factorizations lattice-conic lattice-path-turns list-order-statistics logarithmic-equation
logarithmic-equations logarithmic-product metric-pentagon parabola-tangency periodic-function-intersections
permutation-order plane-solid-section polygon-matching polygon-metric polygon-rectangles polynomial-divisibility
polynomial-integer-triples population-ratios quadratic-floor-sum quadratic-interpolants random-chord-regions
random-pair-order random-point-region rational-extrema rational-fraction-equation rational-recurrence
reciprocal-repunit-series reflected-polygon-area relative-speed rotated-colour-symmetry rotated-conic
rotated-polygon-area rotations seating-adjacency signed-compositions sphere-disk-area sudoku-grid-fill
tangent-circles tangent-spheres tangent-torus tangent-trapezoid tetrahedron-metric triangle-angles
triangle-angulation triangle-area triangle-metric trigonometric-tangencies unit-segment-envelope urn-probability
'''.split())

# Harder pairs, adjudicated by the *predicate and output* for each exact protected statement:
# (1) digit/base filters count or optimize numerals, never digit-token frequency over an interval;
# (2) bank/stamp, adjacency, LCM, extremal-element, neighbour-matching and prime-difference
#     graph conditions are not unrestricted linear subset sums;
# (3) divisibility of sums of a progression of coefficients is not a single Pascal entry;
# (4) a permutation divisible by 22 requires decimal order, parity AND a four-of-eight
#     alternating sum mod 11; cubic/ternary counts are ordered and nonlinear. These are not
#     the parsed three-of-nine linear predicate over F_23. This review grants nothing to a
#     different modulus/cardinality or an arbitrary problem whose topic is 'combinatorics'.
_DISTINCT_PREDICATES = frozenset('''
digit-base-square digit-palindrome-sum double-base-palindrome numeral-base-fixed-points positional-base-divisors
postage-coverage set-neighbour-matchings subset-consecutive-pair subset-lcm-probability maximal-element-set-count
prime-difference-graph-triangles binomial-progression-divisibility digit-permutation-divisibility
ordered-cubic-congruence cyclic-ternary-tuples distinct-remainders modular-divisors
'''.split())


def reviewed_disjoint(goal, protected_pin):
    """Only exact source + positively reviewed object/predicate pairs clear uncertainty."""
    if goal not in ('interval-digit-frequency', 'single-binomial-coefficient', 'three-residue-subset'):
        return False
    target = _TASKS.get(protected_pin)
    return target in _DISTINCT_OBJECTS or target in _DISTINCT_PREDICATES
