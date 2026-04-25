/********************************
Name: Kyle Brown
Problem Set: PS4
Due Date: May 7, 2025
********************************/
import java.io.*;
import java.util.*;

public class PS4 {
    public static void main(String[] args) throws IOException {
       
    	String w1File = args[0]; 
    	String w2File = args[1];
    	String xDataFile = args[2];
    	String yDataFile = args[3];

    	double[][] w1 = loadWeights(w1File); 											//first weight matrix
    	double[][] w2 = loadWeights(w2File); 											//second weight matrix
    	double[][] X = loadXData(xDataFile); 											//input data
    	int[] y = loadYData(yDataFile); 												//output data
    	double[][] Y = convertToOneHot(y); 												//Y outputs are converted to one-hot encoded format
    	int n = X.length; 																//Entries
    	int p = X[0].length - 1; 														//features
    	int epochs = 100; 																//Hyperparameters below
    	double learningRate = 0.25;
    	double lambda = 0.01; 															//regularization 

    	System.out.println("************************************************************");
    	System.out.println("Problem Set: Problem Set 4: Neural Network");
    	System.out.println("Name: Kyle Brown");
    	System.out.println("Syntax: java PS4 " + w1File + " " + w2File + " " + xDataFile + " " + yDataFile);
    	System.out.println("************************************************************");
    	System.out.println("Training Phase: " + xDataFile);
    	System.out.println("--------------------------------------------------------------");
    	System.out.printf("=> Number of Entries (n): %d%n", n);
    	System.out.printf("=> Number of Features (p): %d%n", p);
    	System.out.println("************************************************************");
    	System.out.println("Starting Gradient Descent:");
    	System.out.println("--------------------------------------------------------------");

    	PrintWriter lossWriter = new PrintWriter("loss.txt"); 							//create the files for loss and accuracy
    	PrintWriter accuracyWriter = new PrintWriter("accuracy.txt");

    	double previousLoss = Double.MAX_VALUE;
    	//TRAINING LOOP BELOW
    	for (int epoch = 1; epoch <= epochs; epoch++) { 								
    		double[][] Y_hat = forwardPropagation(X, w1, w2); 							//Performs forward propagation through the neural network to get predictions 
    		double loss = calculateLoss(Y, Y_hat, w1, w2, lambda); 						//Calculates the loss (error) between the true values Y and predicted values Y_hat with regularization
    		double accuracy = calculateAccuracy(Y, Y_hat); 								//Computes the accuracy of the predictions.
    		lossWriter.println(epoch + "," + String.format("%.3f", loss)); 				
    		accuracyWriter.println(epoch + "," + String.format("%.3f", accuracy)); 		
    		double delta = (previousLoss - loss)/previousLoss*100; 						//percent change in loss
    		double epsilon = Math.abs(delta); 											//Takes the absolute value of delta, which is the maximum change 
    		System.out.printf("Epoch %d: Loss of %.2f ", epoch, loss); 					//the below just prints epochs and loss rate
    		if (epoch > 1) {
    			System.out.printf("Delta = %.2f%% Epsilon = %.2f%%)", delta, epsilon);
    		}
    		System.out.println();
    		previousLoss = loss; 														//Updates the previousLoss for the next iteration.
    		backpropagation(X, Y, w1, w2, learningRate, lambda); 						//Performs backpropagation to update the weights w1 and w2 based on the calculated error.
    	}

    	lossWriter.close();
    	accuracyWriter.close();
    	System.out.println("Epochs Required: " + epochs); 								

    	saveWeights(w1, "w1out.txt"); 													
    	saveWeights(w2, "w2out.txt"); 													

    	System.out.println("************************************************************");
    	System.out.println("Testing Phase (first 10 records):");
    	System.out.println("--------------------------------------------------------------");
    	double[][] Y_hat = forwardPropagation(X, w1, w2); 								//performs forward prop again
    	int correctPredictions = 0; 													
    	//TESTING LOOP FOR THE 10 ENTRIES.
    	for (int i = 0; i < Math.min(10, n); i++) { 									
    		int trueLabel = y[i]; 														//gets the true output for the current entry from the y array.
    		int predictedLabel = getPredictedLabel(Y_hat[i]); 							//determine the predicted output based on the network's output for this entry.
    		boolean isCorrect = trueLabel == predictedLabel; 							//Checks if the prediction matches the true label.
    		if (isCorrect) correctPredictions++; 										//If the prediction is correct, increments the correctPredictions counter.
    		System.out.printf("Test Record %d: %d Prediction: %d Correct: %s%n", i + 1, trueLabel, predictedLabel, isCorrect ? "TRUE" : "FALSE"); //prints string for each test record. SHOWS, true label, the predictions, and whether it was T or F.
    	}

    	double accuracy = (double) correctPredictions/Math.min(10, n)*100; 				//calculates accuracy as a percentage 
    	System.out.printf("=> Number of Test Entries (n): %d%n", Math.min(10, n)); 		
    	System.out.printf("=> Accuracy: %.0f%%%n", accuracy); 							
    }//end of Main
    
    private static double sigmoid(double x) {
        return 1/(1 + Math.exp(-x));
    }

    private static double[][] applySigmoid(double[][] matrix) {
        int m = matrix.length;
        int n = matrix[0].length;
        double[][] result = new double[m][n];
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                result[i][j] = sigmoid(matrix[i][j]); 									//h formula
            }
        }
        return result;
    }
    
    private static double[][] forwardPropagation(double[][] X, double[][] W1, double[][] W2) {
        
        double[][] Z1 = Matrix.multiply(X, Matrix.transpose(W1));							
        double[][] H1 = applySigmoid(Z1);												
        double[][] H1WithBias = new double[H1.length][H1[0].length + 1];				//adds bias term
        for (int i = 0; i < H1.length; i++) {											//Copies all elements from H1[i] starting from index 0 and places them into H1WithBias[i] starting from index 1. 0 is the starting index in h1[i], 1 is the starting index in H1WithBias[i].			
            H1WithBias[i][0] = 1.0; 													
            System.arraycopy(H1[i], 0, H1WithBias[i], 1, H1[i].length);					//H1[i] is the source, H1WithBias[i] is the destination. H1[i].length is the parameter for the number of elements to copy from the source array.
        }
        
        double[][] Z2 = Matrix.multiply(H1WithBias, Matrix.transpose(W2));				
        double[][] Y_hat = applySigmoid(Z2);											
        
        return Y_hat;																	
    }
    
    private static double calculateLoss(double[][] Y, double[][] Yhat, double[][] W1, double[][] W2, double lambda) { 
        int n = Y.length;																
        double loss = 0.0;																

        for (int i = 0; i < n; i++) {																					//that spoopy equation be below. //This nested loop calculates the cross-entropy loss for each example and each class. The formula used is the binary cross-entropy loss.
            for (int k = 0; k < 10; k++) {
                loss += -Y[i][k] * Math.log(Yhat[i][k]) - (1 - Y[i][k]) * Math.log(1 - Yhat[i][k]); 
            }
        }
        loss /= n;																		

        double regularization = 0.0;                           															//loop through all the weights, square them, and find the dang sum. IE see below             
        for (int i = 0; i < W1.length; i++) {
            for (int j = 0; j < W1[i].length; j++) {
                regularization += W1[i][j] * W1[i][j]; 																	//l2 regularization
            }
        }
        
        for (int i = 0; i < W2.length; i++) {
            for (int j = 0; j < W2[i].length; j++) {
                regularization += W2[i][j] * W2[i][j];
            }
        }
        regularization *= (lambda/(2 * n));																				//Scales the regularization term by lambda/(2n).
        loss += regularization;																							//Adds the regularization term to the loss.
        return loss;
    }
    
    private static double calculateAccuracy(double[][] Y, double[][] Yhat) { 											//THIS IS ONE-HOT ENCODED
        int correct = 0;										
        for (int i = 0; i < Y.length; i++) {																			
            int trueLabel = getMaxIndex(Y[i]);																			//These just get the max of both yhat and y
            int predictedLabel = getMaxIndex(Yhat[i]);									
            if (trueLabel == predictedLabel) {											
                correct++;																
            }
        }
        return (double) correct/Y.length;																				//ensures floating point division, not int division. //Calculates and returns the accuracy as a fraction.								
    }

    private static int getMaxIndex(double[] array) {
        int maxIndex = 0;
        for (int i = 1; i < array.length; i++) {
            if (array[i] > array[maxIndex]) {
                maxIndex = i;
            }
        }
        return maxIndex;
    }
    
    private static double[][] elementwiseMultiply(double[][] a, double[][] b) { 										//hadamard product	
        int m = a.length;
        int n = a[0].length;
        double[][] result = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                result[i][j] = a[i][j] * b[i][j]; 														
            }
        }
        return result;
    }

    private static double[][] sigmoidDerivative(double[][] z) {															
        int m = z.length;
        int n = z[0].length;
        double[][] result = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sigmoid = sigmoid(z[i][j]);
                result[i][j] = sigmoid * (1 - sigmoid); 																//equation!!!!!
            }
        }
        return result;
    }
    
    private static void backpropagation(double[][] X, double[][] Y, double[][] W1, double[][] W2, double learningRate, double lambda) {
    	int n = X.length; 							//features = n													
    	
    												//Forward propagation!!!!
    	double[][] Z1 = Matrix.multiply(X, Matrix.transpose(W1)); 								
    	double[][] H1 = applySigmoid(Z1); 														
    	double[][] H1WithBias = new double[H1.length][H1[0].length + 1]; 						
    	for (int i = 0; i < H1.length; i++) {
    		H1WithBias[i][0] = 1.0; 
    		System.arraycopy(H1[i], 0, H1WithBias[i], 1, H1[i].length);							
    	}
    	double[][] Z2 = Matrix.multiply(H1WithBias, Matrix.transpose(W2)); 						
    	double[][] Y_hat = applySigmoid(Z2); 													

    												//Back-propagation!
    	double[][] delta2 = new double[Y.length][Y[0].length]; 									
    	for (int i = 0; i < Y.length; i++) {
    		for (int j = 0; j < Y[0].length; j++) {
    			delta2[i][j] = Y_hat[i][j] - Y[i][j];			//calculates the delta2								
    		}
    	}

    	double[][] W2NoBias = Matrix.dropFirstColumn(W2); 										
    	double[][] delta1 = elementwiseMultiply(Matrix.multiply(delta2, W2NoBias), sigmoidDerivative(Z1)); 
    	double[][] gradW2 = Matrix.multiply(Matrix.transpose(delta2), H1WithBias); 				 
    	double[][] gradW1 = Matrix.multiply(Matrix.transpose(delta1), X);						

    	for (int i = 0; i < gradW2.length; i++) {								//These two adds the regularization term to the gradients, skipping the bias terms.						
    		for (int j = 1; j < gradW2[0].length; j++) { 
    			gradW2[i][j] += (lambda/n) * W2[i][j];										
    		}
    	}
    	for (int i = 0; i < gradW1.length; i++) {
    		for (int j = 1; j < gradW1[0].length; j++) {  
    			gradW1[i][j] += (lambda/n) * W1[i][j];
    		}
    	}

    	for (int i = 0; i < W2.length; i++) {									//These two loops update the weights W2 and W1 using the gradients, learning rate, and normalizing by the number of features.		
    		for (int j = 0; j < W2[0].length; j++) {
    			W2[i][j] -= learningRate * gradW2[i][j]/n;
    		}
    	}
    	for (int i = 0; i < W1.length; i++) {
    		for (int j = 0; j < W1[0].length; j++) {
    			W1[i][j] -= learningRate * gradW1[i][j]/n;
    		}
    	}
    }
    
    private static void saveWeights(double[][] weights, String filename) throws IOException {
        PrintWriter writer = new PrintWriter(new FileWriter(filename));
        for (int i = 0; i < weights.length; i++) {
            for (int j = 0; j < weights[i].length; j++) {
                writer.printf("%.4f", weights[i][j]);
                if (j < weights[i].length - 1) {
                    writer.print(",");
                }
            }
            writer.println();
        }
        writer.close();
    }
    
    private static double[][] loadWeights(String filename) throws IOException {
    	List<double[]> weightsList = new ArrayList<>();
        BufferedReader br = new BufferedReader(new FileReader(filename));
        String line;
        while ((line = br.readLine()) != null) {
            String[] values = line.split(",");
            double[] weights = new double[values.length];
            for (int i = 0; i < values.length; i++) {
                weights[i] = Double.parseDouble(values[i]);
            }
            weightsList.add(weights);
        }
        br.close();
        return weightsList.toArray(new double[0][]);
    }
    
    private static double[][] loadXData(String filename) throws IOException {
    	List dataList = new ArrayList();
        BufferedReader br = new BufferedReader(new FileReader(filename));
        String line;
        while ((line = br.readLine()) != null) {
            String[] values = line.split(",");
            double[] data = new double[values.length + 1];
            data[0] = 1.0;
            for (int i = 0; i < values.length; i++) {
                data[i + 1] = Double.parseDouble(values[i]);
            }
            dataList.add(data);
        }
        br.close();
        return (double[][]) dataList.toArray(new double[0][]);
    }
    
    private static int[] loadYData(String filename) throws IOException {
    	List labels = new ArrayList();
        BufferedReader br = new BufferedReader(new FileReader(filename));
        String line;
        while ((line = br.readLine()) != null) {
            labels.add(Integer.parseInt(line.trim())); 								  																			
        }
        br.close();
        int[] result = new int[labels.size()];
        for (int i = 0; i < labels.size(); i++) {
            result[i] = (Integer) labels.get(i);
        }
        return result;
    }

    private static int getPredictedLabel(double[] output) {
        int maxIndex = 0;
        for (int i = 1; i < output.length; i++) {
            if (output[i] > output[maxIndex]) {
                maxIndex = i;
            }
        }
        
        if (maxIndex == 9) {
            return 0;
        } else {
            return maxIndex + 1;
        }
    }
    
    private static double[][] convertToOneHot(int[] y) { 								
        double[][] oneHot = new double[y.length][10]; 				//[y.length][10] holds the one-hot encoded reps.			
        for (int i = 0; i < y.length; i++) { 											
            int label = y[i]; 															
            if (label == 0) {  															
                oneHot[i][9] = 1.0; 								//If the label is 0, it sets the 10th column (index 9) to 1						
            } else {
                oneHot[i][label - 1] = 1.0; 						//For labels 1-9, it sets the corresponding column to 1. The subtraction of 1 aligns the labels with array indices. (label 1 goes to index 0).				
            }
        }
        return oneHot;																	
    }
}//end of PS4