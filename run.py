import torch
from model_components import VideoSaliencyModel

def test_model():
    """
    This function tests the full video saliency model.
    """
    print("--- Testing Full Video Saliency Model ---")

    # Model parameters
    batch_size = 1
    num_frames = 5
    height, width = 224, 224

    # Instantiate the main model
    # This assumes model.py defines VideoSaliencyModel
    try:
        model = VideoSaliencyModel(
            backbone='convnext_xl',
            use_temporal_bottleneck=True,
            num_refinement_steps=2
        )
        model.eval() # Set to evaluation mode for testing
        print("Model instantiated successfully.")
    except Exception as e:
        print(f"Error instantiating model. Ensure VideoSaliencyModel is defined in model.py: {e}")
        return

    # Create a dummy video clip (B, T, C, H, W)
    dummy_video_clip = torch.randn(batch_size, num_frames, 3, height, width)
    print(f"Input video clip shape: {dummy_video_clip.shape}")

    # Pass the clip through the model
    # The model should handle the frame-by-frame processing internally
    with torch.no_grad():
        results = model(dummy_video_clip)

    print("\n--- Model Output ---")
    if isinstance(results, dict) and 'final_saliency' in results:
        final_saliency = results['final_saliency']
        if isinstance(final_saliency, list):
             print(f"Output contains {len(final_saliency)} saliency maps.")
             print(f"Shape of the first saliency map: {final_saliency[0].shape}")
        else:
             print(f"Final saliency shape: {final_saliency.shape}")
    else:
        print("Received unexpected output format from model.")
        print(results)
        
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print("--- Test Complete ---")


if __name__ == "__main__":
    test_model()