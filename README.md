##Synopsis:
- This is a basic form checking program that analyses a person's squat side-on using computer vision and then records reps and whether that person should be squatting deeper or not.

- Here's a clip of the demo working: https://drive.google.com/file/d/1mwQZ1urzjgohooor-LIMmUDKr9_VJDxQ/view?usp=sharing


##Functionality
- It first reads each frame from the video as a NumPy array and retranslates it into a video object that I can use, after that I convert the frame from BGR to RGB as the format of the MediPipe Pose landmarker requires this format and as it's training has been done on these colours it's best to keep this function properly. As it provides it's estimation on where the landmarks are relative to the frame, we note the relevant nodes we need to be able to map the limbs of our choice. Given that it only works one side-on angles at the moment we choose the most visible leg at the beginning of the video. 

- The knee angles are measured from the hip, knee and and ankle vectors with a basic dot product, which is then smoothed over three frames to ensure that irregularities between frames doesn't completely alter the result. A two-state threshold is used to count reps, with movements from the bottom range of motions angle threshold to the top range of motion angle incrementing the rep counter, and the lowest angle recorded over each rep is then compared to the depth target for feedback on whether someone should be squatting deeper.

##Limitations and next steps:
- I would eventually want this to be a full-fledged program that uses the appropriate joint angles based on each person's unique mobility for each exercise and is more flexible with camera angle, which is an insufficient feature of this program for the demo. The leg is chosen from the first frame, which makes it inconvenient to cut the video's parts where you're walking away from the camera to capture the movement patterns and right now it's using recorded videos rather than live relay.

- My next steps include making it pick this feedback from the live stream and the calibrations to be on the specific user's mobility and with more exercises, eventually moving this to mobile.