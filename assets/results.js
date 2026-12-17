'use strict';
window.TRACER_RESULTS = {
  "primary_models": [
    {
      "name": "HY-World 1.5",
      "approx_duration_seconds": 14,
      "resolution": [
        1280,
        704
      ]
    },
    {
      "name": "LingBot-World 2.0 1.3B",
      "approx_duration_seconds": 10,
      "resolution": [
        832,
        480
      ]
    }
  ],
  "quantizers": [
    "GPTQ",
    "TurboBoA",
    "SVDQuant",
    "DVD-Quant"
  ],
  "primary_rows": [
    {
      "model": "HY-World 1.5",
      "precision": "BF16",
      "metrics": {
        "imaging_quality": 68.79,
        "imaging_quality_last3s": 68.44
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "GPTQ",
      "tracer": false,
      "metrics": {
        "imaging_quality": 49.66,
        "imaging_quality_last3s": 39.8
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "GPTQ",
      "tracer": true,
      "metrics": {
        "imaging_quality": 51.73,
        "imaging_quality_last3s": 41.37
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "TurboBoA",
      "tracer": false,
      "metrics": {
        "imaging_quality": 60.22,
        "imaging_quality_last3s": 56.27
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "TurboBoA",
      "tracer": true,
      "metrics": {
        "imaging_quality": 64.51,
        "imaging_quality_last3s": 61.71
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "SVDQuant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 61.06,
        "imaging_quality_last3s": 57.51
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "SVDQuant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 61.93,
        "imaging_quality_last3s": 58.19
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "DVD-Quant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 59.25,
        "imaging_quality_last3s": 51.82
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W3A8",
      "quantizer": "DVD-Quant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 61.54,
        "imaging_quality_last3s": 55.38
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "GPTQ",
      "tracer": false,
      "metrics": {
        "imaging_quality": 66.43,
        "imaging_quality_last3s": 65.33
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "GPTQ",
      "tracer": true,
      "metrics": {
        "imaging_quality": 68.14,
        "imaging_quality_last3s": 67.5
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "TurboBoA",
      "tracer": false,
      "metrics": {
        "imaging_quality": 65.2,
        "imaging_quality_last3s": 63.45
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "TurboBoA",
      "tracer": true,
      "metrics": {
        "imaging_quality": 67.82,
        "imaging_quality_last3s": 66.77
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "SVDQuant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 67.7,
        "imaging_quality_last3s": 66.78
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "SVDQuant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 67.86,
        "imaging_quality_last3s": 67.0
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "DVD-Quant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 66.37,
        "imaging_quality_last3s": 64.59
      }
    },
    {
      "model": "HY-World 1.5",
      "precision": "W4A8",
      "quantizer": "DVD-Quant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 67.09,
        "imaging_quality_last3s": 65.62
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "BF16",
      "metrics": {
        "imaging_quality": 65.97,
        "imaging_quality_last3s": 64.33
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "GPTQ",
      "tracer": false,
      "metrics": {
        "imaging_quality": 48.96,
        "imaging_quality_last3s": 41.11
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "GPTQ",
      "tracer": true,
      "metrics": {
        "imaging_quality": 54.35,
        "imaging_quality_last3s": 47.64
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "TurboBoA",
      "tracer": false,
      "metrics": {
        "imaging_quality": 59.41,
        "imaging_quality_last3s": 54.04
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "TurboBoA",
      "tracer": true,
      "metrics": {
        "imaging_quality": 62.98,
        "imaging_quality_last3s": 59.72
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "SVDQuant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 60.93,
        "imaging_quality_last3s": 58.27
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "SVDQuant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 61.15,
        "imaging_quality_last3s": 59.25
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "DVD-Quant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 62.16,
        "imaging_quality_last3s": 58.07
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W3A8",
      "quantizer": "DVD-Quant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 62.87,
        "imaging_quality_last3s": 59.42
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "GPTQ",
      "tracer": false,
      "metrics": {
        "imaging_quality": 64.36,
        "imaging_quality_last3s": 62.46
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "GPTQ",
      "tracer": true,
      "metrics": {
        "imaging_quality": 65.09,
        "imaging_quality_last3s": 63.44
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "TurboBoA",
      "tracer": false,
      "metrics": {
        "imaging_quality": 64.8,
        "imaging_quality_last3s": 62.72
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "TurboBoA",
      "tracer": true,
      "metrics": {
        "imaging_quality": 65.33,
        "imaging_quality_last3s": 63.48
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "SVDQuant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 65.4,
        "imaging_quality_last3s": 63.77
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "SVDQuant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 65.41,
        "imaging_quality_last3s": 63.98
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "DVD-Quant",
      "tracer": false,
      "metrics": {
        "imaging_quality": 65.17,
        "imaging_quality_last3s": 63.57
      }
    },
    {
      "model": "LingBot-World 2.0 1.3B",
      "precision": "W4A8",
      "quantizer": "DVD-Quant",
      "tracer": true,
      "metrics": {
        "imaging_quality": 65.18,
        "imaging_quality_last3s": 63.86
      }
    }
  ]
};
