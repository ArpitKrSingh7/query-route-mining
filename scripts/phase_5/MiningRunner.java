import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import ca.pfv.spmf.algorithmmanager.DescriptionOfAlgorithm;
import ca.pfv.spmf.algorithmmanager.descriptions.DescriptionAlgoEclat;
import ca.pfv.spmf.algorithmmanager.descriptions.DescriptionAlgoFPGrowth;
import ca.pfv.spmf.algorithmmanager.descriptions.DescriptionAlgoLCMFreq;
import ca.pfv.spmf.algorithms.frequentpatterns.lcm.Transaction;

/** Invoke the official SPMF descriptors without the GUI's preference writes. */
public class MiningRunner {
    public static void main(String[] args) throws Exception {
        if (args.length < 5 || !Files.isRegularFile(Path.of(args[1]))) {
            throw new IllegalArgumentException("Expected algorithm input output support parameters");
        }
        if (args[0].equals("LCMFreq")) {
            int capacity = Integer.getInteger("queryroute.maxTransactionItems", 500);
            if (Transaction.temp.length < capacity) {
                Transaction.temp = new Integer[capacity];
            }
        }
        DescriptionOfAlgorithm algorithm;
        switch (args[0]) {
            case "LCMFreq":
                algorithm = new DescriptionAlgoLCMFreq();
                break;
            case "FPGrowth_itemsets":
                algorithm = new DescriptionAlgoFPGrowth();
                break;
            case "Eclat":
                algorithm = new DescriptionAlgoEclat();
                break;
            default:
                throw new IllegalArgumentException("Unexpected algorithm: " + args[0]);
        }
        algorithm.runAlgorithm(Arrays.copyOfRange(args, 3, args.length), args[1], args[2]);
    }
}
