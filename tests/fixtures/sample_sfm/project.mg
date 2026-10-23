{
    "header": {
        "releaseVersion": "2025.1.0",
        "fileVersion": "2.0",
        "template": true,
        "nodesVersions": {
            "CameraInit": "12.0",
            "ConvertSfMFormat": "2.0",
            "FeatureExtraction": "1.3",
            "FeatureMatching": "2.0",
            "ImageMatching": "2.0",
            "StructureFromMotion": "3.3"
        }
    },
    "graph": {
        "CameraInit_1": {
            "nodeType": "CameraInit",
            "inputs": {
                "viewpoints": [
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1024.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    },
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1026.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    },
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1028.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    },
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1030.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    },
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1032.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    },
                    {
                        "viewId": -1,
                        "poseId": -1,
                        "path": "<DATASET>/IMG_1040.JPG",
                        "intrinsicId": -1,
                        "rigId": -1,
                        "subPoseId": -1,
                        "metadata": ""
                    }
                ]
            },
            "position": [
                0,
                0
            ]
        },
        "FeatureExtraction_1": {
            "nodeType": "FeatureExtraction",
            "inputs": {
                "input": "{CameraInit_1.output}",
                "describerPreset": "high"
            },
            "position": [
                200,
                0
            ]
        },
        "ImageMatching_1": {
            "nodeType": "ImageMatching",
            "inputs": {
                "input": "{FeatureExtraction_1.input}",
                "featuresFolders": [
                    "{FeatureExtraction_1.output}"
                ]
            },
            "position": [
                400,
                0
            ]
        },
        "FeatureMatching_1": {
            "nodeType": "FeatureMatching",
            "inputs": {
                "input": "{ImageMatching_1.input}",
                "featuresFolders": "{ImageMatching_1.featuresFolders}",
                "imagePairsList": "{ImageMatching_1.output}",
                "describerTypes": "{FeatureExtraction_1.describerTypes}"
            },
            "position": [
                600,
                0
            ]
        },
        "StructureFromMotion_1": {
            "nodeType": "StructureFromMotion",
            "inputs": {
                "input": "{FeatureMatching_1.input}",
                "featuresFolders": "{FeatureMatching_1.featuresFolders}",
                "matchesFolders": [
                    "{FeatureMatching_1.output}"
                ],
                "describerTypes": "{FeatureMatching_1.describerTypes}",
                "minNumberOfObservationsForTriangulation": 3
            },
            "position": [
                800,
                0
            ]
        },
        "ConvertSfMFormat_1": {
            "nodeType": "ConvertSfMFormat",
            "inputs": {
                "input": "{StructureFromMotion_1.output}",
                "describerTypes": "{StructureFromMotion_1.describerTypes}",
                "fileExt": "json"
            },
            "position": [
                1000,
                0
            ]
        },
        "ConvertSfMFormat_2": {
            "nodeType": "ConvertSfMFormat",
            "inputs": {
                "input": "{StructureFromMotion_1.output}",
                "describerTypes": "{StructureFromMotion_1.describerTypes}",
                "fileExt": "ply"
            },
            "position": [
                1000,
                160
            ]
        }
    }
}
