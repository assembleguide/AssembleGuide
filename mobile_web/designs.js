window.DESIGNS = [
  {
    "id": "D01",
    "name": "1층 5단계 기본",
    "plate": [
      12,
      6
    ],
    "max_layer": 1,
    "start": [
      1,
      1
    ],
    "steps": [
      {
        "step": 1,
        "block": "R2x4",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "B2x2",
        "ref": 1,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "Y2x8",
        "ref": 1,
        "side": "down",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "B2x4",
        "ref": 2,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 5,
        "block": "R2x2",
        "ref": 3,
        "side": "right",
        "align": "end",
        "rot": 0,
        "layer": 1
      }
    ]
  },
  {
    "id": "D02",
    "name": "2층 6단계 기본",
    "plate": [
      12,
      6
    ],
    "max_layer": 2,
    "start": [
      2,
      3
    ],
    "steps": [
      {
        "step": 1,
        "block": "Y2x8",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "R2x4",
        "ref": 1,
        "side": "up",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "B2x4",
        "ref": 2,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "B2x2",
        "ref": 2,
        "side": "on",
        "align": "start",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 5,
        "block": "Y2x2",
        "ref": 1,
        "side": "on",
        "align": "start",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 6,
        "block": "R2x4",
        "ref": 1,
        "side": "on",
        "align": "end",
        "rot": 0,
        "layer": 2
      }
    ]
  },
  {
    "id": "D03",
    "name": "Two-layer rotation assembly",
    "plate": [
      12,
      6
    ],
    "max_layer": 2,
    "start": [
      2,
      2
    ],
    "steps": [
      {
        "step": 1,
        "block": "Y2x8",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "R2x4",
        "ref": 1,
        "side": "up",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "B2x4",
        "ref": 2,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "B2x4",
        "ref": 1,
        "side": "left",
        "align": "start",
        "rot": 90,
        "layer": 1
      },
      {
        "step": 5,
        "block": "Y2x2",
        "ref": 1,
        "side": "down",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 6,
        "block": "R2x4",
        "ref": 2,
        "side": "on",
        "align": "start",
        "rot": 90,
        "layer": 2
      },
      {
        "step": 7,
        "block": "B2x2",
        "ref": 1,
        "offset": [
          4,
          0
        ],
        "rot": 0,
        "layer": 2
      },
      {
        "step": 8,
        "block": "R2x2",
        "ref": 3,
        "side": "on",
        "align": "end",
        "rot": 0,
        "layer": 2
      }
    ]
  },
  {
    "id": "D04",
    "name": "Relative position assembly",
    "plate": [
      12,
      6
    ],
    "max_layer": 2,
    "start": [
      4,
      2
    ],
    "steps": [
      {
        "step": 1,
        "block": "R2x4",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "B2x4",
        "ref": 1,
        "side": "left",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "Y2x2",
        "ref": 1,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "R2x2",
        "ref": 1,
        "side": "up",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 5,
        "block": "Y2x8",
        "ref": 1,
        "side": "down",
        "align": "center",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 6,
        "block": "B2x2",
        "ref": 3,
        "side": "up",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 7,
        "block": "B2x4",
        "ref": 1,
        "side": "on",
        "align": "start",
        "rot": 90,
        "layer": 2
      },
      {
        "step": 8,
        "block": "R2x2",
        "ref": 2,
        "side": "on",
        "align": "start",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 9,
        "block": "R2x4",
        "ref": 6,
        "side": "on",
        "align": "start",
        "rot": 90,
        "layer": 2
      }
    ]
  },
  {
    "id": "D05",
    "name": "Two-layer novel block assembly",
    "plate": [
      12,
      6
    ],
    "max_layer": 2,
    "start": [
      2,
      2
    ],
    "steps": [
      {
        "step": 1,
        "block": "Y2x8",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "R2x4",
        "ref": 1,
        "side": "up",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "B2x4",
        "ref": 2,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "B2x4",
        "ref": 1,
        "side": "down",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 5,
        "block": "R2x4",
        "ref": 4,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 6,
        "block": "Y2x2",
        "ref": 1,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 7,
        "block": "R2x4",
        "ref": 2,
        "side": "on",
        "align": "start",
        "rot": 90,
        "layer": 2
      },
      {
        "step": 8,
        "block": "B2x4",
        "ref": 1,
        "offset": [
          4,
          0
        ],
        "rot": 90,
        "layer": 2
      },
      {
        "step": 9,
        "block": "R2x2S",
        "ref": 3,
        "side": "on",
        "align": "end",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 10,
        "block": "B2x2S",
        "ref": 6,
        "side": "on",
        "align": "start",
        "rot": 0,
        "layer": 2
      }
    ]
  },
  {
    "id": "D06",
    "name": "New rounded block assembly",
    "plate": [
      12,
      6
    ],
    "max_layer": 2,
    "start": [
      1,
      1
    ],
    "steps": [
      {
        "step": 1,
        "block": "B2x4",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 2,
        "block": "Y2x8",
        "ref": 1,
        "side": "down",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 3,
        "block": "R2x2C",
        "ref": 1,
        "offset": [
          6,
          0
        ],
        "rot": 0,
        "layer": 1
      },
      {
        "step": 4,
        "block": "R2x2",
        "ref": 2,
        "side": "right",
        "align": "start",
        "rot": 0,
        "layer": 1
      },
      {
        "step": 5,
        "block": "R2x2S",
        "ref": 2,
        "side": "on",
        "align": "end",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 6,
        "block": "B2x2S",
        "ref": 2,
        "side": "on",
        "align": "start",
        "rot": 0,
        "layer": 2
      },
      {
        "step": 7,
        "block": "Y2x2",
        "ref": 1,
        "side": "on",
        "align": "end",
        "rot": 0,
        "layer": 2
      }
    ]
  }
];
window.DESIGN_LABELS = {"D01": "컬러 직사각형", "D02": "2층 컬러 직사각형", "D03": "회전 블록 조립", "D04": "상대 위치 조립", "D05": "새 블록 2층 조립", "D06": "새 블록 R2x2C 2층 조립"};
