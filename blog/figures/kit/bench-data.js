// Measured on Ironwood by labs/tpu-experiments/bench-and-profile, from results/ironwood-sweep/summary.csv: output tokens/s, then
// time per output token and inter-token latency in ms, by concurrency limit and workload
export const DATA = {
  1: {
    '1k1k': { Output: 189.4005, tpotP50: 5.2399, tpotP90: 5.3152, tpotP99: 5.3496, itlP50: 5.2128, itlP90: 5.4185, itlP99: 6.638 },
    '8k1k': { Output: 188.552, tpotP50: 5.1451, tpotP90: 5.2281, tpotP99: 5.2723, itlP50: 5.1329, itlP90: 5.3207, itlP99: 6.3056 },
    '1k8k': { Output: 190.0516, tpotP50: 5.2571, tpotP90: 5.2824, tpotP99: 5.3106, itlP50: 5.2305, itlP90: 5.4116, itlP99: 6.4444 },
  },
  2: {
    '1k1k': { Output: 371.085, tpotP50: 5.3057, tpotP90: 5.3552, tpotP99: 5.365, itlP50: 5.2675, itlP90: 5.4199, itlP99: 6.5532 },
    '8k1k': { Output: 365.5522, tpotP50: 5.2749, tpotP90: 5.3108, tpotP99: 5.3348, itlP50: 5.1495, itlP90: 5.3236, itlP99: 6.4549 },
    '1k8k': { Output: 375.7135, tpotP50: 5.2653, tpotP90: 5.3121, tpotP99: 5.3337, itlP50: 5.2412, itlP90: 5.3908, itlP99: 6.7197 },
  },
  4: {
    '1k1k': { Output: 724.6629, tpotP50: 5.3864, tpotP90: 5.4295, tpotP99: 5.4492, itlP50: 5.3094, itlP90: 5.5035, itlP99: 6.7468 },
    '8k1k': { Output: 692.4132, tpotP50: 5.5056, tpotP90: 5.6019, tpotP99: 5.6318, itlP50: 5.2032, itlP90: 5.3851, itlP99: 7.2504 },
    '1k8k': { Output: 730.3903, tpotP50: 5.3624, tpotP90: 5.4069, tpotP99: 5.412, itlP50: 5.3287, itlP90: 5.4934, itlP99: 6.4596 },
  },
  8: {
    '1k1k': { Output: 1385.557, tpotP50: 5.4252, tpotP90: 5.4698, tpotP99: 5.4813, itlP50: 5.3, itlP90: 5.471, itlP99: 7.6979 },
    '8k1k': { Output: 1232.2175, tpotP50: 5.9914, tpotP90: 6.2402, tpotP99: 6.3013, itlP50: 5.3589, itlP90: 5.5481, itlP99: 8.2316 },
    '1k8k': { Output: 1340.3147, tpotP50: 5.6952, tpotP90: 5.8004, tpotP99: 5.8048, itlP50: 5.5829, itlP90: 6.7323, itlP99: 7.088 },
  },
  16: {
    '1k1k': { Output: 2582.6321, tpotP50: 5.773, tpotP90: 5.8417, tpotP99: 5.8659, itlP50: 5.5604, itlP90: 5.7596, itlP99: 18.722 },
    '8k1k': { Output: 2123.3603, tpotP50: 6.9651, tpotP90: 7.2835, tpotP99: 7.6816, itlP50: 5.5773, itlP90: 5.9721, itlP99: 97.8546 },
    '1k8k': { Output: 2613.4308, tpotP50: 5.7673, tpotP90: 5.7875, tpotP99: 5.7951, itlP50: 5.702, itlP90: 5.9449, itlP99: 7.0277 },
  },
  32: {
    '1k1k': { Output: 4634.047, tpotP50: 6.5253, tpotP90: 6.6605, tpotP99: 6.7353, itlP50: 6.1213, itlP90: 6.4918, itlP99: 19.5453 },
    '8k1k': { Output: 3264.3683, tpotP50: 9.0793, tpotP90: 9.9674, tpotP99: 10.4376, itlP50: 6.3867, itlP90: 6.9294, itlP99: 99.2719 },
    '1k8k': { Output: 4807.1335, tpotP50: 6.3423, tpotP90: 6.4194, tpotP99: 6.4293, itlP50: 6.2579, itlP90: 6.5129, itlP99: 7.9935 },
  },
  64: {
    '1k1k': { Output: 7228.7458, tpotP50: 8.2684, tpotP90: 8.5339, tpotP99: 8.6712, itlP50: 7.3728, itlP90: 8.2793, itlP99: 30.5743 },
    '8k1k': { Output: 4416.7526, tpotP50: 13.3845, tpotP90: 15.0623, tpotP99: 16.4894, itlP50: 8.0149, itlP90: 8.6102, itlP99: 100.719 },
    '1k8k': { Output: 7693.844, tpotP50: 7.8311, tpotP90: 7.8794, tpotP99: 7.9081, itlP50: 7.5676, itlP90: 8.3247, itlP99: 11.4751 },
  },
  128: {
    '1k1k': { Output: 10345.6222, tpotP50: 11.6716, tpotP90: 12.2388, tpotP99: 12.4806, itlP50: 9.7865, itlP90: 11.3104, itlP99: 34.787 },
    '8k1k': { Output: 5351.8407, tpotP50: 22.4358, tpotP90: 24.8894, tpotP99: 26.8287, itlP50: 11.9063, itlP90: 93.8953, itlP99: 102.6965 },
    '1k8k': { Output: 11205.8528, tpotP50: 10.8924, tpotP90: 11.0052, tpotP99: 11.0688, itlP50: 10.6971, itlP90: 11.3177, itlP99: 21.9715 },
  },
  256: {
    '1k1k': { Output: 13475.0207, tpotP50: 18.1739, tpotP90: 19.3874, tpotP99: 19.8987, itlP50: 14.4434, itlP90: 31.6422, itlP99: 60.0583 },
    '8k1k': { Output: 6172.4378, tpotP50: 38.9986, tpotP90: 42.7089, tpotP99: 44.5326, itlP50: 18.665, itlP90: 100.6787, itlP99: 106.1174 },
    '1k8k': { Output: 14910.3679, tpotP50: 16.5388, tpotP90: 16.7594, tpotP99: 16.9593, itlP50: 16.0914, itlP90: 17.4938, itlP99: 35.422 },
  },
  512: {
    '1k1k': { Output: 16076.234, tpotP50: 29.0134, tpotP90: 32.0416, tpotP99: 33.3574, itlP50: 23.6401, itlP90: 29.7728, itlP99: 105.9755 },
    '8k1k': { Output: 6553.6984, tpotP50: 68.7998, tpotP90: 73.9567, tpotP99: 76.1308, itlP50: 33.5052, itlP90: 111.056, itlP99: 114.7892 },
    '1k8k': { Output: 17245.4314, tpotP50: 28.3407, tpotP90: 28.7986, tpotP99: 28.9412, itlP50: 27.7482, itlP90: 31.4557, itlP99: 54.6614 },
  },
};
