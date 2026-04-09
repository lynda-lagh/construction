# Technical Write-up — Equipment Utilization & Activity Classification System

## Design Decisions & Trade-offs

### 1. Microservices Architecture
**Decision:** Split into 5 independent services (Vision, Analytics, DB Writer, API, UI)
- **Pros:** Independent scaling, technology flexibility, fault isolation
- **Cons:** Network overhead, operational complexity
- **Trade-off:** Added Kafka messaging complexity for better scalability

### 2. Kafka as Message Broker
**Decision:** Async messaging between services instead of direct HTTP calls
- **Pros:** Decoupling, buffering during spikes, persistence
- **Cons:** Latency (~100ms), operational overhead
- **Trade-off:** Eventual consistency vs. real-time synchronization

### 3. YOLOv8 Segmentation (besti.pt) vs Detection
**Decision:** Use YOLOv8-seg with custom model for construction equipment
- **Pros:** Pixel-level masks enable articulated part analysis (arm, bucket, drum)
- **Cons:** Slower than bbox-only (15 FPS vs 30 FPS)
- **Trade-off:** Accuracy over speed for activity classification

## Articulated Equipment Challenge Solution

### Problem
Detecting "arm-only" motion (e.g., excavator digging while body is static)

### Solution: Multi-Component Motion Analysis

1. **Segmentation Mask Extraction**
   - trained  YOLOv8-seg on dataset with construction equipment to get pixel-level equipment masks
   - Apply connected components analysis to separate body from articulated parts

2. **Part Detection Algorithm**
   ```
   Main body = largest connected component
   Articulated part = smaller component (5-50% of total area)
   ```

3. **Motion Source Classification**
   - **Arm-only motion:** Small component moves, large component static
   - **Full-body motion:** Both components move together
   - **No motion:** Both components static

4. **Equipment-Specific Rules**
   | Equipment | Arm Activity | Body Activity | Classification |
   |-----------|--------------|---------------|----------------|
   | Excavator | Low position | Static | DIGGING |
   | Excavator | High position | Static | SWINGING |
   | Loader | Raised | Moving | CARRYING |
   | Mixer | Rotation detected | Static | MIXING |

### Implementation Details
- Connected components analysis on segmentation masks
- Temporal tracking of centroid positions for motion detection
- Rotation detection via mask moment analysis (for mixer drums)
- Hysteresis (8-frame confirmation) to prevent state flickering

## Activity Classification Model

### Input Signals
1. **Bbox displacement** - Whole equipment movement
2. **Mask optical flow** - Pixel-level motion within mask
3. **Part position analysis** - Relative position of articulated components
4. **Temporal consistency** - Activity history over last 5 frames

### Classification Logic
```
IF body_moving → MOVING/TRANSPORTING/WORKING
ELSE IF arm_moving AND arm_position = HIGH → SWINGING
ELSE IF arm_moving AND arm_position = LOW → DIGGING
ELSE IF rotation_detected → MIXING
ELSE IF vertical_oscillation → PILE_DRIVING
ELSE → WAITING/IDLE
```

### Cross-Object Interactions
- IoU-based overlap detection between equipment pairs
- LOADING: Excavator/Loader overlapping with Truck
- BEING_LOADED: Truck receiving material
- LIFTING: Crane with suspended load

## Re-ID Implementation

### Challenge
Maintain equipment identity across occlusions and re-appearances

### Two-Stage Matching
1. **IoU Matching** (primary): Position-based tracking with motion prediction
2. **Appearance Matching** (fallback): Color histogram similarity for re-entry

### Track Management
- Max age: 30 frames (1.2s at 25 FPS)
- Class locking: Track keeps first detected class permanently
- Velocity prediction: Predict position during brief occlusions

## Performance Characteristics

| Metric | Value |
|--------|-------|
| End-to-end latency | ~200ms (Kafka + processing) |
| Detection rate | 15 FPS (configurable) |
| Analytics publish | Every 2 seconds |
| DB flush batch | Every 50 detections or 3 seconds |
| Track persistence | 30 frames max age |

## Future Improvements

1. Using depth as i saw in some papers 
2. training a model with segmented parts of each equipement will help 
